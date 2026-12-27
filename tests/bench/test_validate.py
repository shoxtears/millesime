import json
import stat
import sys
from pathlib import Path

import pytest

from millesime.bench.codex_cli import CodexClient, CodexExec, CodexFailed, CodexItem
from millesime.llm import RecordStore

# Answers every item with its own question, the way the CLI writes its last message to `-o`.
_FAKE_CLI = """#!{python}
import json, sys
args = sys.argv[1:]
prompt = sys.stdin.read()
log = {log!r}
with open(log, "a") as handle:
    handle.write(json.dumps({{"args": args, "prompt": prompt}}) + "\\n")
skip = {skip!r}
lines = ["```"]
for line in prompt.splitlines():
    if line.startswith('{{"id"'):
        item = json.loads(line)
        if item["data"]["q"] not in skip:
            lines.append(json.dumps({{"id": item["id"], "echo": item["data"]["q"]}}))
open(args[args.index("-o") + 1], "w").write("\\n".join(lines))
sys.exit({status})
"""


def fake_cli(directory: Path, *, skip: tuple[str, ...] = (), status: int = 0) -> Path:
    path = directory / "codex"
    path.write_text(
        _FAKE_CLI.format(
            python=sys.executable, log=str(directory / "calls"), skip=skip, status=status
        )
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def calls(directory: Path) -> list[dict]:
    log = directory / "calls"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def client(tmp_path: Path, binary: Path | None) -> CodexClient:
    records = RecordStore(tmp_path / "records.sqlite", tmp_path / "packs")
    return CodexClient(records, None if binary is None else CodexExec(binary))


def items(n: int) -> list[CodexItem]:
    return [CodexItem(f"item-{i}", {"q": f"question {i}"}) for i in range(n)]


def echoes(reply: dict) -> bool:
    return isinstance(reply.get("echo"), str)


def test_items_are_sent_fifty_at_a_time_and_answers_come_back_by_item(tmp_path):
    cli = client(tmp_path, fake_cli(tmp_path))

    replies = cli.ask("Echo.", items(51), valid=echoes)

    assert {key: reply["echo"] for key, reply in replies.items() if reply} == {
        f"item-{i}": f"question {i}" for i in range(51)
    }
    assert len(calls(tmp_path)) == 2
    args = calls(tmp_path)[0]["args"]
    assert args[:4] == ["exec", "-m", "gpt-6.1-sol", "-c"]
    assert 'model_reasoning_effort="low"' in args
    assert args[args.index("-s") + 1] == "read-only"
    assert args[-1] == "-"
    assert "do not use tools" in calls(tmp_path)[0]["prompt"].lower()
    assert "item-0" not in calls(tmp_path)[0]["prompt"]


def test_a_missing_reply_is_asked_once_more_and_then_counts_as_no_answer(tmp_path):
    cli = client(tmp_path, fake_cli(tmp_path, skip=("question 1",)))

    replies = cli.ask("Echo.", items(3), valid=echoes)

    assert replies["item-1"] is None
    assert replies["item-0"] is not None
    assert len(calls(tmp_path)) == 2
    assert "question 0" not in calls(tmp_path)[1]["prompt"]


def test_stored_replies_are_replayed_without_the_cli(tmp_path):
    first = client(tmp_path, fake_cli(tmp_path, skip=("question 1",)))
    live = first.ask("Echo.", items(3), valid=echoes)
    first.export("pack", "Echo.", items(3))

    offline = client(tmp_path / "other", None)
    packed = CodexClient(RecordStore(tmp_path / "empty.sqlite", tmp_path / "packs"), None)

    assert packed.ask("Echo.", items(3), valid=echoes) == live
    with pytest.raises(CodexFailed):
        offline.ask("Echo.", items(3), valid=echoes)


def test_a_failed_run_records_nothing(tmp_path):
    cli = client(tmp_path, fake_cli(tmp_path, status=1))

    with pytest.raises(CodexFailed):
        cli.ask("Echo.", items(2), valid=echoes)

    assert cli.missing("Echo.", items(2)) == items(2)


def test_a_run_without_a_single_usable_line_is_a_failure_and_not_a_verdict(tmp_path):
    cli = client(tmp_path, fake_cli(tmp_path, skip=("question 0", "question 1")))

    with pytest.raises(CodexFailed):
        cli.ask("Echo.", items(2), valid=echoes)

    assert cli.missing("Echo.", items(2)) == items(2)
