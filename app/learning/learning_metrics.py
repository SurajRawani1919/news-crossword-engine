"""Difficulty numbers for one puzzle."""
from __future__ import annotations

from app.config import load_settings
from app.models import Play


def difficulty_loss(solved: list[int]) -> float:
    """Mean squared distance from 5.5 words. 0.25 is the best possible score."""
    centre = load_settings()["target"]["centre"]
    return round(sum((s - centre) ** 2 for s in solved) / len(solved), 3)


def verdict(solved: float) -> str:
    target = load_settings()["target"]
    return "too hard" if solved < target["low"] else "too easy" if solved > target["high"] else "on target"


def scores(games: list[list[Play]]) -> dict[str, list[int]]:
    """Words solved by each persona in each game."""
    return {play.persona: [g[i].words_solved for g in games] for i, play in enumerate(games[0])}


def games_loss(games: list[list[Play]]) -> float:
    """Average difficulty loss over all games of one puzzle."""
    return round(sum(difficulty_loss([p.words_solved for p in g]) for g in games) / len(games), 3)
