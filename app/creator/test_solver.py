"""Test-solve clues before print, as newspapers do.

The solver sees the day's headlines and one clue per answer, never the answer, the story or any
player's results. Its hit rate estimates how open a clue is to someone who did not read the story.
How far to trust that estimate is learned from the real players.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel

from app.config import load_settings
from app.llm.llm_client import LLM
from app.llm.prompt_templates import render
from app.models import LEVELS, Article, Candidate, Level
from app.player.answer_evaluator import normalise
from app.utils.logger import get_logger

log = get_logger(__name__)


class Guess(BaseModel):
    n: int
    guess: str = ""


class Guesses(BaseModel):
    items: list[Guess]


def rate_access(candidates: list[Candidate], articles: list[Article], llm: LLM) -> None:
    """Set candidate.access[level] to the share of blind tries that found the answer."""
    cfg = load_settings()
    tries = cfg["creator"]["test_solves"]
    headlines = "\n".join(f"- {a.title}" for a in articles)

    def one(level: Level) -> set[int]:
        # One level per request, so an easy clue can not help with the hard one.
        clues = "\n".join(f"{i}. ({len(c.answer)} letters) {c.clues[level]}"
                          for i, c in enumerate(candidates) if level in c.clues)
        reply = llm.ask("You test-solve crossword clues before print. Reply with JSON only.",
                        render("test_solver", headlines=headlines, clues=clues), Guesses,
                        cfg["llm"]["test_solver_model"], cfg["llm"]["test_solver_effort"])
        return {g.n for g in reply.items
                if 0 <= g.n < len(candidates) and normalise(g.guess) == candidates[g.n].answer}

    jobs = [level for level in LEVELS for _ in range(tries) if any(level in c.clues for c in candidates)]
    with ThreadPoolExecutor(5) as pool:
        found = list(zip(jobs, pool.map(one, jobs)))
    for i, candidate in enumerate(candidates):
        candidate.access = {level: sum(i in hits for lv, hits in found if lv == level) / tries
                            for level in candidate.clues}
    for level in LEVELS:
        rates = [c.access[level] for c in candidates if level in c.access]
        if rates:
            log.info("test solve: %s clues found %.0f%% of the time", level, 100 * sum(rates) / len(rates))
