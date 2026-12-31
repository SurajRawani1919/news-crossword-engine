"""Atomic JSON persistence."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from app.utils.retry import with_retry


def save_json(path: Path, data: Any) -> None:
    """Write via a temp file so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # OneDrive and antivirus can hold the target open for a moment on Windows.
    with_retry(lambda: os.replace(temp, path), 5, (PermissionError,), 0.2, f"saving {path.name}")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
