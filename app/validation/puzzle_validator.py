"""Whole-puzzle rules, the export format, and a bridge to the supplied check_puzzle.py."""
from __future__ import annotations

import importlib.util
from functools import lru_cache
from typing import Any

from app.config import ROOT
from app.models import Article, Play, Puzzle, export_topic
from app.validation.grid_validator import find_entries, grid_errors


class PuzzleError(ValueError):
    """The puzzle breaks a rule and must not be used."""


def validate_puzzle(puzzle: Puzzle, articles: list[Article]) -> None:
    """Raise PuzzleError unless every structural and sourcing rule holds."""
    errors = grid_errors(puzzle.grid)
    if not errors:
        listed = {w.id: (w.direction, w.row, w.col, w.answer) for w in puzzle.words}
        if find_entries(puzzle.grid) != listed:
            errors.append("word list does not match the grid")
    if len(puzzle.words) != 8 or len({w.answer for w in puzzle.words}) != 8:
        errors.append("need exactly 8 different words")
    published = {(a.url, a.title, a.published_date) for a in articles}
    for w in puzzle.words:
        s = w.candidate.source
        if (s.url, s.title, s.published_date) not in published or s.published_date != puzzle.news_date:
            errors.append(f"{w.id}: source is not in the {puzzle.news_date} edition")
        if not 3 <= len(w.answer) <= 9:
            errors.append(f"{w.id}: bad length")
    if errors:
        raise PuzzleError("; ".join(errors))


def export_puzzle(puzzle: Puzzle, plays: list[Play]) -> dict[str, Any]:
    """The exact file format of sample_puzzle.json."""
    return {
        "puzzle_id": puzzle.puzzle_id,
        "news_date": puzzle.news_date,
        "grid": puzzle.grid,
        "words": [{
            "id": w.id, "direction": w.direction, "row": w.row, "col": w.col, "answer": w.answer, "clue": w.clue,
            "topic": export_topic(w.candidate.category), "source": w.candidate.source.model_dump(),
        } for w in puzzle.words],
        "plays": [p.model_dump(include={"persona", "attempts", "gave_up", "words_solved"}) for p in plays],
    }


@lru_cache(maxsize=1)
def _checker():
    spec = importlib.util.spec_from_file_location("check_puzzle", ROOT / "check_puzzle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def official_errors(data: dict[str, Any]) -> list[str]:
    """Problems found by the assignment's own checker, unmodified."""
    return _checker().check(data)
