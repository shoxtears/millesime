"""The training run on a tiny random model on CPU; the real models need the GPU."""

import json

import pytest
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from sentence_transformers.base.sampler import DefaultBatchSampler
from sentence_transformers.sentence_transformer.modules import Normalize, Pooling, Transformer
from training.recall import article_recall
from training.train import TrainingSettings, make_trainer, train
from transformers import BertConfig, BertModel, BertTokenizer

from millesime.index.model import SentenceTransformerEmbedder
from millesime.index.spec import EmbedderSpec

WORDS = [f"mot{i}" for i in range(40)]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A random two-layer model saved like any sentence-transformers model."""
    home = tmp_path_factory.mktemp("tiny")
    vocabulary = home / "vocab.txt"
    vocabulary.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]))
    config = BertConfig(
        vocab_size=45,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
    )
    BertModel(config).save_pretrained(home / "bert")
    BertTokenizer(vocab_file=str(vocabulary)).save_pretrained(home / "bert")
    body = Transformer(str(home / "bert"), max_seq_length=32)
    modules = [body, Pooling(16, pooling_mode="cls"), Normalize()]
    SentenceTransformer(modules=modules, device="cpu").save_pretrained(
        str(home / "model"), create_model_card=False
    )
    return home / "model"


@pytest.fixture
def data(tmp_path):
    def text(n):
        return " ".join(WORDS[(n + i) % 40] for i in range(6))

    pairs = []
    for n in range(24):
        heldout = n >= 18
        negatives = [{"cid": f"a{(n + 1) % 18}", "hash": "h", "text": text(n + 1), "kind": "bm25"}]
        pairs.append(
            {
                "question": text(n),
                "cid": f"a{n}",
                "hash": f"h{n}",
                "positive": text(n),
                "heldout": heldout,
                "negatives": [] if heldout else negatives[: n % 2],
            }
        )
    corpus = [{"hash": f"h{n}", "cid": f"a{n}", "text": text(n)} for n in range(24)]
    folder = tmp_path / "data"
    folder.mkdir()
    for name, records in (("pairs", pairs), ("corpus", corpus)):
        (folder / f"{name}.jsonl").write_text("".join(f"{json.dumps(r)}\n" for r in records))
    return folder


def settings(tiny, data, out, **changes):
    values = {
        "base": str(tiny),
        "data": data,
        "out": out,
        "epochs": 2,
        "batch_size": 6,
        "mini_batch_size": 3,
        "device": "cpu",
        "min_free_gb": 0,
    }
    return TrainingSettings(**(values | changes))


def test_training_saves_a_model_and_the_recall_of_each_epoch(tiny, data, tmp_path):
    out = tmp_path / "model"
    state = train(settings(tiny, data, out))
    assert state.finished
    assert [point.epoch for point in state.history] == [0, 1, 2]
    assert all(0 <= point.recall <= 1 for point in state.history)
    assert (out / "modules.json").is_file()
    assert SentenceTransformer(str(out), device="cpu").encode("mot1").shape == (16,)


def test_a_run_stopped_by_its_time_limit_is_resumed(tiny, data, tmp_path):
    out = tmp_path / "model"
    stopped = train(settings(tiny, data, out, time_limit_minutes=0))
    assert not stopped.finished
    assert stopped.step >= 1
    assert list(out.glob("checkpoint-*"))
    resumed = train(settings(tiny, data, out, time_limit_minutes=60))
    assert resumed.finished
    assert resumed.step == 2 * resumed.history[1].step  # the second epoch was not cut short
    assert resumed.seconds >= stopped.seconds


def test_the_trainer_keeps_the_pairs_of_one_article_apart(tiny, data, tmp_path):
    """Two chunks of one article in a batch would count each as a wrong answer to the other."""
    pairs = [json.loads(line) for line in (data / "pairs.jsonl").read_text().splitlines()]
    for number, pair in enumerate(pairs[:18]):
        pair["cid"] = f"a{number // 2}"
        pair["negatives"] = []
        pair["positive"] = f"mot{number // 2} mot{20 + number % 2}"
    (data / "pairs.jsonl").write_text("".join(f"{json.dumps(p)}\n" for p in pairs))
    trainer = make_trainer(settings(tiny, data, tmp_path / "model", batch_size=6))
    article = {f"mot{n} mot{20 + half}": n for n in range(9) for half in (0, 1)}
    sampler = trainer.get_train_dataloader().batch_sampler
    dataset = trainer.train_dataset
    assert isinstance(sampler, DefaultBatchSampler)
    assert isinstance(dataset, Dataset)
    for epoch in range(2):
        sampler.set_epoch(epoch)
        for batch in sampler:
            rows = dataset.to_list()
            rows = [rows[i] for i in batch]
            own = [article[row["positive"]] for row in rows]
            assert len(set(own)) == len(own)
            for row, cid in zip(rows, own, strict=True):
                assert article[row["negative_1"]] != cid
                assert article[row["negative_2"]] != cid
                assert not {article[row["negative_1"]], article[row["negative_2"]]} & set(own)


def test_only_the_top_layers_are_trained(tiny, data, tmp_path):
    before = SentenceTransformer(str(tiny), device="cpu").state_dict()
    out = tmp_path / "model"
    train(settings(tiny, data, out, trainable_layers=1, learning_rate=0.01))
    after = SentenceTransformer(str(out), device="cpu").state_dict()
    changed = {name for name in before if not before[name].equal(after[name])}
    assert changed
    assert all("encoder.layer.1." in name for name in changed)


def test_training_texts_are_padded_to_a_few_lengths(tiny, data, tmp_path):
    trainer = make_trainer(settings(tiny, data, tmp_path / "model", pad_to=16))
    batch = next(iter(trainer.get_train_dataloader()))
    widths = {value.shape[1] for name, value in batch.items() if name.endswith("input_ids")}
    assert widths
    assert all(width % 16 == 0 for width in widths)


def test_the_saved_model_loads_as_a_local_directory(tiny, data, tmp_path):
    out = tmp_path / "model"
    train(settings(tiny, data, out, pad_to=16))
    spec = EmbedderSpec(name=str(out), revision=None)
    embedder = SentenceTransformerEmbedder(spec, tmp_path, device="cpu")
    vectors = embedder.encode_documents(["mot1 mot2", "mot3"])
    assert vectors.shape == (2, 16)
    assert embedder.encode_query("mot1 mot2") @ vectors[0] == pytest.approx(1, abs=1e-5)
    assert embedder.key.startswith("model@")
    # Padding is a training measure; the saved model reads text like its base does.
    assert "pad_to_multiple_of" not in (out / "sentence_bert_config.json").read_text()


def test_recall_counts_articles_not_chunks():
    ranked = {"q": ["b", "b", "b", "b", "b", "a"]}
    assert article_recall(ranked, {"q": "a"}, k=2) == 1.0
    assert article_recall(ranked, {"q": "a"}, k=1) == 0.0
