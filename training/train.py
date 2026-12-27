"""Fine-tune a candidate embedder on the pairs of `training.build_data`.

    bash .local/locked.sh uv run --no-sync python -m training.train \\
        --base BAAI/bge-m3 --name bge-m3-fiscal

The defaults are what fits on a Mac with 16 GB: bge-m3 trained whole in float32 runs out of
memory with the optimiser state alone, and texts padded to their own length give MPS a new
graph and new buffers at almost every step.

Running it again resumes from the last checkpoint. The model with the best recall on the
held-out articles is left in `.local/models/<name>/`.
"""

import argparse
import contextlib
import json
import os
import random
import re
import shutil
import subprocess
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from datasets import Dataset
from pydantic import BaseModel
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.base.modules.transformer import ProcessingKwargs
from sentence_transformers.base.sampler import DefaultBatchSampler
from sentence_transformers.sentence_transformer.losses import CachedMultipleNegativesRankingLoss
from sentence_transformers.sentence_transformer.modules import Transformer
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from millesime.config import Settings
from millesime.index.spec import SPECS, EmbedderSpec, model_cache
from training.batches import article_batches
from training.recall import article_recall
from training.selection import Seeds

_NEGATIVES = 2
_CHECKPOINT_SECONDS = 15 * 60
_STATE = "training_state.json"
_EVAL_BATCH = 16
# Growth of swap during the run beyond which the machine is paging the model.
_MAX_SWAP_GROWTH_GB = 6.0
# Above this share of what Metal recommends, an allocation fails instead of paging.
_MPS_LIMITS = {
    "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.75",
    "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.65",
}
_GB = 1024**3


class TrainingSettings(BaseModel, frozen=True):
    base: str
    """A name of `SPECS`, or a directory holding a model."""
    data: Path
    out: Path
    epochs: int = 2
    batch_size: int = 64
    mini_batch_size: int = 4
    """What sets the memory in use; the cached loss keeps the large batch for the negatives."""
    learning_rate: float = 2e-5
    warmup: float = 0.1
    trainable_layers: int = 6
    """The top layers of the encoder; the embeddings and the layers below are frozen."""
    max_seq_length: int = 512
    """No chunk is longer, so nothing is cut."""
    pad_to: int = 128
    """Lengths are rounded up to a multiple of this, so that few tensor shapes occur."""
    time_limit_minutes: float = 170
    min_free_gb: float = 15
    seed: int = 0
    device: Literal["cpu", "mps"] = "mps"


class Point(BaseModel):
    epoch: int
    step: int
    recall: float
    swap_gb: float


class TrainingState(BaseModel):
    history: list[Point] = []
    step: int = 0
    seconds: float = 0
    """Over all the runs that trained this model."""
    finished: bool = False
    stopped_because: str = ""


class _Pair(BaseModel):
    question: str
    cid: str
    positive: str
    heldout: bool
    negatives: list[dict[str, str]]


class _Chunk(BaseModel):
    cid: str
    text: str


def train(settings: TrainingSettings) -> TrainingState:
    spec = _spec(settings)
    corpus = _read(settings.data / "corpus.jsonl", _Chunk)
    heldout = [p for p in _read(settings.data / "pairs.jsonl", _Pair) if p.heldout]
    settings.out.mkdir(parents=True, exist_ok=True)
    state_path = settings.out / _STATE
    state = (
        TrainingState.model_validate_json(state_path.read_bytes())
        if state_path.is_file()
        else TrainingState()
    )
    if state.finished:
        return state

    trainer = make_trainer(settings)
    run = _Run(settings, spec, trainer.model, state, heldout, corpus)
    trainer.add_callback(run)
    if not state.history:
        run.evaluate(epoch=0, step=0)
    checkpoints = sorted(
        settings.out.glob("checkpoint-*"),
        key=lambda p: int(re.sub(r"\D", "", p.name)),
    )
    trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
    return run.state


def make_trainer(settings: TrainingSettings, *, max_steps: int = -1) -> "ArticleTrainer":
    """The model loaded and set up, on the training pairs; `max_steps` cuts a trial short."""
    spec = _spec(settings)
    if settings.device == "mps":
        # Read when Metal first allocates, which is when the model is loaded.
        for name, value in _MPS_LIMITS.items():
            os.environ.setdefault(name, value)
    model = SentenceTransformer(
        spec.name,
        revision=spec.revision,
        cache_folder=str(model_cache(Settings.load().local_dir)),
        device=settings.device,
        model_kwargs={"dtype": torch.float32},
        processor_kwargs={"padding_side": spec.padding_side},
    )
    # The spec formats the texts: no prompt from the model's own configuration.
    model.default_prompt_name = None
    model.max_seq_length = settings.max_seq_length
    _transformer(model).processing_kwargs = ProcessingKwargs(
        text={"pad_to_multiple_of": settings.pad_to}
    )
    _train_top_layers(model, settings.trainable_layers)
    if settings.device == "mps":
        # Buffers of one forward pass are not kept for the next.
        model.register_forward_hook(lambda *_: torch.mps.empty_cache())

    pairs = [p for p in _read(settings.data / "pairs.jsonl", _Pair) if not p.heldout]
    rows = _rows(pairs, spec, settings.seed)
    return ArticleTrainer(
        rows,
        model=model,
        args=SentenceTransformerTrainingArguments(
            output_dir=str(settings.out),
            num_train_epochs=settings.epochs,
            max_steps=max_steps,
            per_device_train_batch_size=settings.batch_size,
            learning_rate=settings.learning_rate,
            warmup_steps=settings.warmup,
            seed=settings.seed,
            save_strategy="no",
            save_total_limit=1,
            logging_steps=10,
            report_to="none",
            use_cpu=settings.device == "cpu",
            dataloader_pin_memory=False,
            disable_tqdm=True,
        ),
        train_dataset=Dataset.from_dict(rows.columns),
        loss=CachedMultipleNegativesRankingLoss(model, mini_batch_size=settings.mini_batch_size),
    )


def _transformer(model: SentenceTransformer) -> Transformer:
    first = model[0]
    if not isinstance(first, Transformer):
        raise ValueError("the model does not start with a transformer")
    return first


def _train_top_layers(model: SentenceTransformer, count: int) -> None:
    backbone = model.transformers_model
    if backbone is None:
        raise ValueError("the model has no transformer to train")
    encoder = getattr(backbone, "encoder", backbone)
    layers = getattr(encoder, "layer", None) or getattr(encoder, "layers", None)
    if not isinstance(layers, torch.nn.ModuleList) or count < 1:
        raise ValueError("no layers to train")
    backbone.requires_grad_(False)
    for layer in layers[-count:]:
        layer.requires_grad_(True)


def _save(model: SentenceTransformer, directory: Path) -> None:
    """Without the padding of training, which the model would otherwise keep."""
    transformer = _transformer(model)
    padding, transformer.processing_kwargs = transformer.processing_kwargs, ProcessingKwargs()
    try:
        model.save_pretrained(str(directory), create_model_card=False)
    finally:
        transformer.processing_kwargs = padding


def _spec(settings: TrainingSettings) -> EmbedderSpec:
    return SPECS.get(settings.base) or EmbedderSpec(name=settings.base, revision=None)


@dataclass(frozen=True, slots=True)
class _Rows:
    columns: dict[str, list[str]]
    own: list[str]
    negatives: list[set[str]]
    """The articles of each row's negatives."""


class _ArticleBatches(DefaultBatchSampler):
    """The same batches in every epoch, so that their number is known, in another order."""

    def __init__(self, rows: _Rows, dataset: Dataset, batch_size: int, seed: int) -> None:
        super().__init__(dataset, batch_size=batch_size, drop_last=False, seed=seed)
        self._batches = article_batches(rows.own, rows.negatives, batch_size, random.Random(seed))

    def __iter__(self) -> Iterator[list[int]]:
        order = list(range(len(self._batches)))
        random.Random(f"{self.seed}:{self.epoch}").shuffle(order)
        for number in order:
            yield self._batches[number]

    def __len__(self) -> int:
        return len(self._batches)


class ArticleTrainer(SentenceTransformerTrainer):
    """A trainer whose batches keep articles apart; the library only keeps equal texts apart."""

    def __init__(self, rows: _Rows, **arguments: Any) -> None:  # noqa: ANN401
        self._rows = rows
        super().__init__(**arguments)

    def get_batch_sampler(
        self,
        dataset: Dataset,
        batch_size: int,
        drop_last: bool,
        valid_label_columns: list[str] | None = None,
        generator: torch.Generator | None = None,
        seed: int = 0,
    ) -> DefaultBatchSampler:
        return _ArticleBatches(self._rows, dataset, batch_size, seed)


class _Run(TrainerCallback):
    """Checkpoints, limits, and the recall on the held-out articles after each epoch."""

    def __init__(
        self,
        settings: TrainingSettings,
        spec: EmbedderSpec,
        model: SentenceTransformer,
        state: TrainingState,
        heldout: list[_Pair],
        corpus: list[_Chunk],
    ) -> None:
        self.settings = settings
        self.state = state
        self._spec = spec
        self._model = model
        self._heldout = heldout
        self._corpus = corpus
        self._started = self._saved = time.monotonic()
        self._before = state.seconds
        self._swap = _swap_gb()

    def evaluate(self, *, epoch: int, step: int) -> None:
        """Keep the model if no earlier epoch did better on the held-out questions."""
        training = self._model.training
        recall = self._recall()
        self._model.train(training)
        trained = [p.recall for p in self.state.history if p.epoch]
        self.state.history.append(Point(epoch=epoch, step=step, recall=recall, swap_gb=_swap_gb()))
        # The base model (epoch 0) is for comparison and is never the result.
        if epoch and (not trained or recall > max(trained)):
            _save(self._model, self.settings.out)
        self._write()
        print(f"epoch {epoch}, step {step}: held-out recall@5 {recall:.4f}", flush=True)

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> TrainerControl:
        self.state.step = state.global_step
        if reason := self._must_stop():
            self.state.stopped_because = reason
            control.should_training_stop = True
            control.should_save = True
        elif time.monotonic() - self._saved >= _CHECKPOINT_SECONDS:
            control.should_save = True
        return control

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        self._saved = time.monotonic()
        self._write()

    def on_epoch_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> TrainerControl:
        epoch = round(state.epoch or 0)
        complete = state.global_step >= (state.max_steps * epoch) // int(args.num_train_epochs)
        if complete and all(point.epoch != epoch for point in self.state.history):
            self.evaluate(epoch=epoch, step=state.global_step)
            # So that a resumed run does not repeat an epoch that has been scored.
            control.should_save = True
        return control

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        self.state.finished = state.global_step >= state.max_steps
        if self.state.finished:
            self.state.stopped_because = ""
        self._write()

    def _must_stop(self) -> str:
        if self._seconds() >= self.settings.time_limit_minutes * 60:
            return "time limit"
        if shutil.disk_usage(self.settings.out).free < self.settings.min_free_gb * _GB:
            return "low disk space"
        if _swap_gb() - self._swap > _MAX_SWAP_GROWTH_GB:
            return "swapping"
        return ""

    def _seconds(self) -> float:
        # A run resumed after a time limit is allowed its own limit on top of what was spent.
        return time.monotonic() - self._started

    def _write(self) -> None:
        self.state.seconds = self._before + self._seconds()
        (self.settings.out / _STATE).write_text(
            self.state.model_dump_json(indent=2) + "\n", "utf-8"
        )

    def _recall(self) -> float:
        documents = self._encode([self._spec.format_document(c.text) for c in self._corpus])
        queries = self._encode([self._spec.format_query(p.question) for p in self._heldout])
        order = (queries @ documents.T).argsort(dim=1, descending=True)
        ranked = {
            str(number): [self._corpus[i].cid for i in row]
            for number, row in enumerate(order.tolist())
        }
        gold = {str(number): pair.cid for number, pair in enumerate(self._heldout)}
        return article_recall(ranked, gold)

    def _encode(self, texts: list[str]) -> torch.Tensor:
        half = (
            torch.autocast("mps", dtype=torch.float16)
            if self.settings.device == "mps"
            else contextlib.nullcontext()
        )
        with half:
            vectors = self._model.encode(
                texts,
                prompt="",
                batch_size=_EVAL_BATCH,
                normalize_embeddings=True,
                convert_to_tensor=True,
                show_progress_bar=False,
            )
        return vectors.float().cpu()


def _rows(pairs: Sequence[_Pair], spec: EmbedderSpec, seed: int) -> _Rows:
    """Every row needs as many negatives as the others: missing ones are drawn at random."""
    chooser = random.Random(seed)
    columns: dict[str, list[str]] = {
        name: [] for name in ("anchor", "positive", "negative_1", "negative_2")
    }
    articles: list[set[str]] = []
    for pair in pairs:
        negatives = [(n["cid"], n["text"]) for n in pair.negatives][:_NEGATIVES]
        while len(negatives) < _NEGATIVES:
            other = chooser.choice(pairs)
            if other.cid != pair.cid:
                negatives.append((other.cid, other.positive))
        columns["anchor"].append(spec.format_query(pair.question))
        columns["positive"].append(spec.format_document(pair.positive))
        for number, (_, text) in enumerate(negatives, 1):
            columns[f"negative_{number}"].append(spec.format_document(text))
        articles.append({cid for cid, _ in negatives})
    return _Rows(columns, [pair.cid for pair in pairs], articles)


def _read[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    # split("\n"), not splitlines(): the law's text may contain U+2028.
    return [model.model_validate_json(line) for line in path.read_text("utf-8").split("\n") if line]


def _swap_gb() -> float:
    """0 where the figure is not available."""
    try:
        done = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return 0.0
    used = re.search(r"used = ([\d.]+)M", done.stdout)
    return float(used[1]) / 1024 if used else 0.0


def main() -> None:
    settings = Settings.load()
    manifest = json.loads((Path(__file__).parent.parent / "data/splits/manifest.json").read_bytes())
    seed = int(Seeds(manifest["protocol_commit"]).hash("trainer")[:8], 16)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, choices=sorted(SPECS))
    parser.add_argument("--name", required=True, help="directory under .local/models")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--mini-batch-size", type=int, default=4)
    parser.add_argument("--time-limit", type=float, default=170, help="minutes, for this run")
    parser.add_argument("--trainable-layers", type=int, default=6)
    arguments = parser.parse_args()
    base: str = arguments.base
    name: str = arguments.name
    state = train(
        TrainingSettings(
            base=base,
            data=settings.local_dir / "training",
            out=settings.local_dir / "models" / name,
            epochs=arguments.epochs,
            batch_size=arguments.batch_size,
            mini_batch_size=arguments.mini_batch_size,
            time_limit_minutes=arguments.time_limit,
            trainable_layers=arguments.trainable_layers,
            seed=seed,
        )
    )
    print(state.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
