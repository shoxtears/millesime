"""Generated blocks in Markdown, and the scan for numbers typed by hand."""

import re
from collections.abc import Mapping

_BLOCK = re.compile(r"(<!-- report:([\w.-]+) -->)(.*?)(<!-- /report -->)", re.DOTALL)
_OPENING = re.compile(r"<!-- report:")
_CLOSING = re.compile(r"<!-- /report -->")
_UNITS = (
    r"%|‰|€|\$|percent|points?|USD|EUR|ms|s|sec(?:onds?)?|minutes?|min|hours?|h|days?|"
    r"[KMGT]B|x|times|cases?|questions?|articles?|versions?|chunks?|runs?|tokens?|calls?"
)
_HAND_TYPED = re.compile(
    rf"(?<![\w.@/-])(?:\$\s?\d+(?:[.,]\d+)*|\d+(?:[.,]\d+)*\s?(?:{_UNITS})(?![\w-]))",
    re.IGNORECASE,
)

ALLOWED: tuple[tuple[str, str], ...] = ()
"""(exact match, reason) for numbers that are not measurements."""


def fill(text: str, contents: Mapping[str, str]) -> str:
    """Every block gets the content of its name; an unknown name or a broken marker raises."""
    found = list(_BLOCK.finditer(text))
    if not len(found) == len(_OPENING.findall(text)) == len(_CLOSING.findall(text)):
        raise ValueError("a report marker is not closed or not opened")
    unknown = sorted({m[2] for m in found} - contents.keys())
    if unknown:
        raise ValueError(f"unknown report blocks: {', '.join(unknown)}")
    return _BLOCK.sub(lambda m: f"{m[1]}{contents[m[2]]}{m[4]}", text)


def hand_typed(text: str, allowed: tuple[tuple[str, str], ...] = ALLOWED) -> list[str]:
    """`line N: match` for every number with a unit that no program wrote."""
    outside = _BLOCK.sub(lambda m: "\n" * m[0].count("\n"), text)
    permitted = {match for match, _ in allowed}
    return [
        f"line {number}: {match[0]}"
        for number, line in enumerate(outside.split("\n"), start=1)
        for match in _HAND_TYPED.finditer(line)
        if match[0] not in permitted
    ]
