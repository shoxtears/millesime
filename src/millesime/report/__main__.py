"""`python -m millesime.report build | check | gate | gold --reason "..." | list-gate --system S |
route --split S [--reason "..." [--again]] | claims --split S [--reason "..." [--again]]`.

`build` writes results, figures and generated blocks; `check` fails when one of them differs;
`gate` scores every stored run again; `gold` reads the test split once, logged, after the
confirmatory run; `list-gate` adds a fitted gate to `data/confirmatory.json`, to be committed
before the test run; `route` replays the route from stored runs into `reports/route.json`;
`claims` runs the claim check over stored answers into `reports/claims.json`. A closed split is
replayed once; `--again` with `--reason` replaces its section and keeps what it replaced.
No command calls a model or needs the database.
"""

import argparse
from pathlib import Path

from millesime.config import Settings
from millesime.report import claims
from millesime.report.build import build, check, eval_gate
from millesime.report.corpus import CorpusStore
from millesime.report.gate_list import list_gate
from millesime.report.gold import extract_test_gold
from millesime.report.route import SPLITS, counts_text, write_section


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("build", "check", "gate", "gold", "list-gate", "route", "claims")
    )
    parser.add_argument("--reason", help="why the test split is read; goes to the access log")
    parser.add_argument("--system", choices=("single_pass", "agent"), help="for list-gate")
    parser.add_argument("--split", choices=SPLITS, help="for route and claims")
    parser.add_argument(
        "--again", action="store_true", help="replay a closed split once more, with --reason"
    )
    arguments = parser.parse_args()
    if arguments.again and not (arguments.reason or "").strip():
        parser.error("--again needs --reason")
    root = Path(".")
    if arguments.command == "list-gate":
        if arguments.system is None:
            parser.error("list-gate needs --system")
        print(list_gate(arguments.system, root=root))
        return
    if arguments.command == "gold":
        print(extract_test_gold(arguments.reason or "", root=root))
        return
    data_dir = Settings.load().data_dir
    corpus = CorpusStore(data_dir)
    if arguments.command == "route":
        if arguments.split is None:
            parser.error("route needs --split")
        section = write_section(
            arguments.split, arguments.reason, root=root, corpus=corpus, again=arguments.again
        )
        print(counts_text(arguments.split, section))
        return
    if arguments.command == "claims":
        if arguments.split not in claims.SPLITS:
            parser.error(f"claims needs --split {' or '.join(claims.SPLITS)}")
        checked = claims.write_section(
            arguments.split, arguments.reason, root=root, corpus=corpus, again=arguments.again
        )
        print(claims.counts_text(arguments.split, checked))
        return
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
