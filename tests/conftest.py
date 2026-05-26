from __future__ import annotations

from pathlib import Path
import sys
_REPO_ROOT = str(Path(__file__).resolve().parents[1])


def pytest_configure(config) -> None:
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

