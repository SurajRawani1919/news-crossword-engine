"""An LLM that plays one puzzle as one persona, one guess at a time."""
from __future__ import annotations

from typing import Callable

from pydantic import BaseModel

from app.config import load_settings
from app.llm.llm_client import LLM
from app.llm.prompt_templates import render
from app.models import Attempt, ClueView, Play, PlayerView
from app.player.answer_evaluator import normalise
from app.player.personas import Persona


class Move(BaseModel):
    word: str
    guess: str = ""


class PlayerAgent:
    """Receives a PlayerView and a yes/no check function, so it cannot reach the answers."""

    def __init__(self, persona: Persona, knowledge: str, llm: LLM) -> None:
        cfg = load_settings()["llm"]
        self.persona, self.llm = persona, llm
        self.model, self.effort = cfg["player_model"], cfg["player_effort"]
        self.system = render("player_agent", description=persona.description, knowledge=knowledge)

    def play(self, view: PlayerView, check: Callable[[str, str], bool]) -> Play:
        """Try each word at most once, stopping at the persona's limit of misses in a row."""
        remaining = {c.id: c for c in view.clues}
        letters: dict[tuple[int, int], str] = {}
        attempts: list[Attempt] = []
        marks: list[str] = []
        misses = solved = 0
        while remaining and misses < self.persona.miss_limit:
            move = self._next_move(remaining, letters, marks)
            clue = remaining.pop(move.word)
            guess = normalise(move.guess)
            attempts.append(Attempt(word=clue.id, guess=guess))
            if check(clue.id, guess):
                solved, misses = solved + 1, 0
                letters.update(zip(cells_of(clue), guess))
                marks.append(f"{clue.id} {guess}: correct")
            else:
                misses += 1
                marks.append(f"{clue.id} {guess or '(blank)'}: wrong")
        return Play(persona=self.persona.name, attempts=attempts, words_solved=solved,
                    gave_up=misses >= self.persona.miss_limit)

    def _next_move(self, remaining: dict[str, ClueView], letters: dict, marks: list[str]) -> Move:
        clues = "\n".join(
            f"{c.id} ({c.length} letters) [{' '.join(letters.get(cell, '_') for cell in cells_of(c))}] {c.clue}"
            for c in remaining.values()
        )
        prompt = render("player_turn", clues=clues, marks="\n".join(marks) or "none yet")
        move = self.llm.ask(self.system, prompt, Move, self.model, self.effort)
        word = move.word.strip().upper()
        if word not in remaining:  # a slip naming a finished or unknown word: a blank on the next one
            return Move(word=next(iter(remaining)), guess="")
        return Move(word=word, guess=move.guess)


def cells_of(clue: ClueView) -> list[tuple[int, int]]:
    dr, dc = (0, 1) if clue.direction == "across" else (1, 0)
    return [(clue.row + dr * i, clue.col + dc * i) for i in range(clue.length)]
