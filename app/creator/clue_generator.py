"""Write clues at three difficulty levels, then have them reviewed against the article."""
from __future__ import annotations

import re

from pydantic import BaseModel

from app.config import load_settings
from app.creator.word_selector import CREATOR_SYSTEM, same_root
from app.llm.llm_client import LLM
from app.llm.prompt_templates import render
from app.models import LEVELS, Article, Candidate
from app.player.answer_evaluator import normalise
from app.utils.logger import get_logger

log = get_logger(__name__)
MIN_GROUNDING = 4
MIN_OTHER = 3


class ClueSet(BaseModel):
    answer: str
    easy: str
    medium: str
    hard: str


class ClueSets(BaseModel):
    items: list[ClueSet]


class Scores(BaseModel):
    grounding: int
    clarity: int
    unambiguous: int
    relevance: int


class Review(BaseModel):
    answer: str
    familiarity: int
    scores: dict[str, Scores]


class Reviews(BaseModel):
    items: list[Review]


def gives_away(clue: str, answer: str) -> bool:
    """True when the clue contains the answer (check_puzzle.py's rule) or a form of it."""
    if answer in normalise(clue):
        return True
    return any(same_root(normalise(w), answer) for w in re.findall(r"[^\W\d_]{4,}", clue))


def write_clues(candidates: list[Candidate], articles: list[Article], guidelines: list[str], llm: LLM) -> list[Candidate]:
    """Fill in reviewed clues. Clues failing any check are dropped, and so are clueless answers."""
    cfg = load_settings()["llm"]
    text = {a.id: f"{a.title}\n{a.content}" for a in articles}
    lessons = ""
    if guidelines:
        lessons = "Lessons from how earlier puzzles were played:\n" + "\n".join(f"- {g}" for g in guidelines)
    written = llm.ask(
        CREATOR_SYSTEM,
        render("clue_generation", guidelines=lessons,
               answers=_by_article(candidates, text, lambda c: f"ANSWER {c.answer} (evidence: {c.evidence})")),
        ClueSets, cfg["creator_model"], cfg["creator_effort"],
    )
    clues = {c.answer.upper(): c for c in written.items}
    for candidate in candidates:
        if item := clues.get(candidate.answer):
            options = {level: getattr(item, level).strip() for level in LEVELS}
            candidate.clues = {k: v for k, v in options.items() if v and not gives_away(v, candidate.answer)}
    candidates = [c for c in candidates if c.clues]

    reviewed = llm.ask(
        "You are a strict crossword editor and fact checker. Reply with JSON only.",
        render("clue_review", items=_by_article(
            candidates, text,
            lambda c: f"ANSWER {c.answer}\n" + "\n".join(f"  {level}: {clue}" for level, clue in c.clues.items()))),
        Reviews, cfg["creator_model"], cfg["creator_effort"],
    )
    return apply_reviews(candidates, {r.answer.upper(): r for r in reviewed.items})


def apply_reviews(candidates: list[Candidate], reviews: dict[str, Review]) -> list[Candidate]:
    """Keep only clues that were reviewed and passed."""
    kept, failed = [], 0
    for candidate in candidates:
        review = reviews.get(candidate.answer)
        if review is None:
            continue
        passed, totals = {}, []
        for level, clue in candidate.clues.items():
            s = review.scores.get(level)
            if s and s.grounding >= MIN_GROUNDING and min(s.clarity, s.unambiguous, s.relevance) >= MIN_OTHER:
                passed[level] = clue
                totals.append((s.grounding + s.clarity + s.unambiguous + s.relevance) / 4)
            else:
                failed += 1
        if passed:
            candidate.clues = passed
            candidate.familiarity = min(5, max(1, review.familiarity))
            candidate.quality = sum(totals) / len(totals)
            kept.append(candidate)
    log.info("clue review: %d answers kept, %d clues rejected", len(kept), failed)
    return kept


def _by_article(candidates: list[Candidate], text: dict[str, str], line) -> str:
    parts = []
    for article_id in dict.fromkeys(c.article_id for c in candidates):
        parts.append(f"ARTICLE: {text[article_id]}\n" + "\n".join(line(c) for c in candidates if c.article_id == article_id))
    return "\n\n---\n\n".join(parts)
