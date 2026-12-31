"""Prompts live in prompts/*.txt and use $name placeholders."""
from __future__ import annotations

from string import Template

from app.config import PROMPT_DIR


def render(name: str, **values: object) -> str:
    text = (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")
    return Template(text).substitute({k: str(v) for k, v in values.items()})
