"""`python -m millesime.report build | check | gate | gold --reason "..."`.

`build` writes results, figures and generated blocks; `check` fails when one of them differs;
`gate` scores every stored run again; `gold` reads the test split once, logged, after the
confirmatory run. No command calls a model or needs the database.
"""

import argparse
from pathlib import Path

from millesime.config import Settings
from millesime.report.build import build, check, eval_gate
from millesime.report.corpus import CorpusStore
from millesime.report.gold import extract_test_gold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "check", "gate", "gold"))
    parser.add_argument("--reason", help="why the test split is read; goes to the access log")
    arguments = parser.parse_args()
    root = Path(".")
    if arguments.command == "gold":
        print(extract_test_gold(arguments.reason or "", root=root))
        return
    data_dir = Settings.load().data_dir
    corpus = CorpusStore(data_dir)
    if arguments.command == "build":
        build(root, corpus=corpus, data_dir=data_dir)
        return
    if arguments.command == "check":
        problems = check(root, corpus=corpus, data_dir=data_dir)
    else:
        problems, summary = eval_gate(root, corpus=corpus, data_dir=data_dir)
        print(summary)
    if problems:
        raise SystemExit("\n".join(problems))
    print("no difference")


if __name__ == "__main__":
    main()
