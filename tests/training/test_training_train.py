"""The training run on a tiny random model on CPU; the real models need the GPU."""

import json

import pytest

pytest.importorskip("accelerate")
pytest.importorskip("datasets")

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Normalize, Pooling, Transformer
from training.recall import article_recall
from training.train import TrainingSettings, train
from transformers import BertConfig, BertModel, BertTokenizer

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
    assert resumed.step == 6  # 18 pairs, batches of 6, two epochs
    assert resumed.seconds >= stopped.seconds


def test_recall_counts_articles_not_chunks():
    ranked = {"q": ["b", "b", "b", "b", "b", "a"]}
    assert article_recall(ranked, {"q": "a"}, k=2) == 1.0
    assert article_recall(ranked, {"q": "a"}, k=1) == 0.0
