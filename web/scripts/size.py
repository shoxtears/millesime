"""Print the size of the static copy, total and gzipped, and what takes it up."""

import gzip
import sys
from collections import Counter
from pathlib import Path


def main() -> None:
    root = Path(sys.argv[1])
    plain: Counter[str] = Counter()
    packed: Counter[str] = Counter()
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        parts = path.relative_to(root).parts
        part = "/".join(parts[:2]) if parts[0] in ("snapshot", "_next") else "pages"
        content = path.read_bytes()
        plain[part] += len(content)
        packed[part] += len(gzip.compress(content, mtime=0))
    for part, size in plain.most_common():
        print(f"{size / 1e6:8.2f} MB {packed[part] / 1e6:8.2f} MB gzipped  {part}")
    print(f"{plain.total() / 1e6:8.2f} MB {packed.total() / 1e6:8.2f} MB gzipped  total")


if __name__ == "__main__":
    main()
