"""One module per prompt of the systems, and the hash of all of them for the run manifest."""

import hashlib
from pathlib import Path


def prompts_hash() -> str:
    """Over every prompt a system can send, the shared answer prompt included."""
    from millesime.answer.prompt import PROMPT_VERSION

    files = sorted(Path(__file__).parent.glob("*.py"))
    content = b"".join(path.read_bytes() for path in files)
    return hashlib.sha256(content + PROMPT_VERSION.encode()).hexdigest()
