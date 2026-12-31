"""The only object that holds the answer key during play. It answers one question: right or wrong?"""
from __future__ import annotations

import re
import unicodedata

from app.models import ClueView, PlayerView, Puzzle


def normalise(text: str) -> str:
    """Upper-case A-Z only: accents folded, spaces and punctuation removed."""
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Z]", "", folded.upper())


class AnswerEvaluator:
    def __init__(self, puzzle: Puzzle) -> None:
        self.__answers = {w.id: w.answer for w in puzzle.words}

    def check(self, word_id: str, guess: str) -> bool:
        return bool(guess) and self.__answers[word_id] == guess


def make_player_view(puzzle: Puzzle) -> PlayerView:
    """Copy only the shape and clues of a puzzle; letters, sources and topics stay behind."""
    return PlayerView(
        open_cells=["".join("#" if ch == "#" else "." for ch in row) for row in puzzle.grid],
        clues=[ClueView(id=w.id, direction=w.direction, row=w.row, col=w.col, length=len(w.answer), clue=w.clue)
               for w in puzzle.words],
    )
