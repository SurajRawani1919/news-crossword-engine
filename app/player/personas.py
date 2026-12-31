"""The three fixed player personas."""
from __future__ import annotations

import hashlib
import json

from pydantic import BaseModel

from app.config import CONFIG_DIR, PROMPT_DIR, load_settings


class Persona(BaseModel, frozen=True):
    name: str
    full_access: tuple[str, ...]
    miss_limit: int
    description: str


def load_personas() -> dict[str, Persona]:
    raw = json.loads((CONFIG_DIR / "personas.json").read_text(encoding="utf-8"))
    return {name: Persona(name=name, **values) for name, values in raw.items()}


def player_fingerprint() -> str:
    """Hash of everything that defines the player, logged every round to show it never changed."""
    llm = load_settings()["llm"]
    parts = [
        (CONFIG_DIR / "personas.json").read_text(encoding="utf-8"),
        (PROMPT_DIR / "player_agent.txt").read_text(encoding="utf-8"),
        (PROMPT_DIR / "player_turn.txt").read_text(encoding="utf-8"),
        llm["player_model"], llm["player_effort"],
    ]
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]
