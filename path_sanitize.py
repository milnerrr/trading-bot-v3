"""Single path-component sanitisation for directory and file names.

``pathlib.Path`` treats ``/`` (and on Windows ``\\``) inside a string operand as
multiple components, so values like ``BTC/USD`` must never be interpolated raw
into path segments.
"""

from __future__ import annotations

import re
from typing import Final

# Path separators plus characters reserved or problematic on common filesystems.
_UNSAFE: Final = re.compile(r'[/\\:\*\?"<>\|]|[\x00-\x1f]')
_REPEATED_UNDERSCORES: Final = re.compile(r"_+")


def sanitize_path_component(name: str, *, replacement: str = "_") -> str:
    """Return a value safe to use as one ``Path`` segment (no nested dirs).

    Empty or reserved-looking results fall back to ``\"unknown\"``.
    """
    s = str(name).strip()
    if not s:
        return "unknown"
    s = _UNSAFE.sub(replacement, s)
    if replacement:
        s = _REPEATED_UNDERSCORES.sub(replacement, s).strip(replacement)
    # Windows: trailing space/dot; strip for portability.
    s = s.rstrip(". ")
    if not s or s in (".", ".."):
        return "unknown"
    return s
