"""Project paths and settings."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
LOG_DIR = ROOT / "logs"
PROMPT_DIR = ROOT / "prompts"


@lru_cache(maxsize=1)
def load_settings() -> dict[str, Any]:
    """Read settings.json, letting .env choose the LLM provider."""
    load_dotenv(ROOT / ".env")
    settings = json.loads((CONFIG_DIR / "settings.json").read_text(encoding="utf-8"))
    settings["llm"]["provider"] = os.getenv("LLM_PROVIDER") or settings["llm"]["provider"]
    return settings
