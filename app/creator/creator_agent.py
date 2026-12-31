"""The crossword creator: news in, validated puzzle out, steered by the current strategy."""
from __future__ import annotations

from pathlib import Path

from app.config import load_settings
from app.creator.candidate_ranker import Plan, PuzzlePlanner
from app.creator.clue_generator import write_clues
from app.creator.crossword_builder import number_words, to_grid
from app.creator.test_solver import rate_access
from app.creator.word_selector import select_words
from app.learning.learning_repository import Strategy
from app.llm.llm_client import LLM
from app.models import Article, Candidate, PlacedWord, Puzzle
from app.player.personas import load_personas
from app.storage.json_repository import load_json, save_json
from app.utils.logger import get_logger
from app.validation.puzzle_validator import validate_puzzle

log = get_logger(__name__)


class CreatorError(RuntimeError):
    """No valid eight-word puzzle could be made. Never answered with a smaller one."""


class CreatorAgent:
    def __init__(self, llm: LLM, strategy: Strategy) -> None:
        self.llm, self.strategy = llm, strategy
        self.cfg = load_settings()["creator"]

    def generate(self, articles: list[Article], news_date: str, puzzle_id: str, cache: Path, variant: int = 0) -> Puzzle:
        """Build one puzzle. Candidates are cached, so an interrupted run can resume.

        A variant is another puzzle from the same candidates, used by the control experiment.
        """
        candidates: list[Candidate] = []
        if cache.exists():
            candidates = [Candidate.model_validate(c) for c in load_json(cache)]
        for attempt in range(3):
            if len(candidates) < self.cfg["min_candidates"]:
                candidates = self._add_candidates(candidates, articles)
                save_json(cache, [c.model_dump() for c in candidates])
            if len(candidates) >= self.cfg["min_candidates"]:
                seed = self.cfg["seed"] + int(news_date.replace("-", "")) + attempt + 1000 * variant
                planner = PuzzlePlanner(candidates, self.strategy.player_model, list(load_personas().values()), seed)
                if plan := planner.plan(self.cfg["search_iterations"]):
                    puzzle = assemble(plan, candidates, puzzle_id, news_date)
                    validate_puzzle(puzzle, articles)
                    log.info("%s built: %s | predicted %s", puzzle_id,
                             ", ".join(f"{w.id} {w.answer}/{w.level}" for w in puzzle.words), puzzle.predicted)
                    return puzzle
            log.warning("no layout from %d candidates; asking for more", len(candidates))
        raise CreatorError(f"No valid puzzle for {news_date} from {len(candidates)} candidates")

    def _add_candidates(self, existing: list[Candidate], articles: list[Article]) -> list[Candidate]:
        words = select_words(articles, self.strategy.headline_share, self.llm)
        fresh = write_clues(words, articles, self.strategy.guidelines, self.llm)
        rate_access(fresh, articles, self.llm)
        known = {c.answer for c in existing}
        return existing + [c for c in fresh if c.answer not in known]


def assemble(plan: Plan, candidates: list[Candidate], puzzle_id: str, news_date: str) -> Puzzle:
    by_answer = {c.answer: c for c in candidates}
    words = []
    for word_id, p in number_words(plan.layout):
        candidate, level = by_answer[p.answer], plan.levels[p.answer]
        words.append(PlacedWord(
            id=word_id, direction="down" if p.down else "across", row=p.row + 1, col=p.col + 1, answer=p.answer,
            clue=candidate.clues[level], level=level, candidate=candidate,
        ))
    return Puzzle(puzzle_id=puzzle_id, news_date=news_date, grid=to_grid(plan.layout), words=words,
                  predicted=plan.predicted)
