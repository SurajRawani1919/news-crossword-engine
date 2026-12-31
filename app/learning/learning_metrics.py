"""Difficulty numbers for one puzzle."""
from __future__ import annotations

from app.config import load_settings
from app.models import Play


def difficulty_loss(solved: list[int]) -> float:
    """Mean squared distance from 5.5 words. 0.25 is the best possible score."""
    centre = load_settings()["target"]["centre"]
    return round(sum((s - centre) ** 2 for s in solved) / len(solved), 3)


def verdict(solved: int) -> str:
    target = load_settings()["target"]
    return "too hard" if solved < target["low"] else "too easy" if solved > target["high"] else "on target"


def in_target(plays: list[Play]) -> int:
    return sum(verdict(p.words_solved) == "on target" for p in plays)
