"""`reports/index.json`: each step of the index build records its own numbers."""

from pathlib import Path

from pydantic import JsonValue, TypeAdapter

REPORT_PATH = Path("reports/index.json")

_REPORT = TypeAdapter(dict[str, JsonValue])


def update_report(section: str, value: JsonValue, path: Path = REPORT_PATH) -> None:
    report = _REPORT.validate_json(path.read_bytes()) if path.exists() else {}
    report[section] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_REPORT.dump_json(report, indent=2) + b"\n")
