"""Create one puzzle and have it played, saving each stage so a stopped run can resume."""
from __future__ import annotations

from app.config import DATA_DIR
from app.creator.creator_agent import CreatorAgent
from app.learning.learning_repository import Strategy
from app.llm.llm_client import LLM
from app.models import Article, Play, Puzzle
from app.news.news_repository import fetch_news
from app.player.persona_manager import run_all_personas
from app.storage.json_repository import load_json, save_json
from app.validation.puzzle_validator import PuzzleError, export_puzzle, official_errors


def run_puzzle(news_date: str, puzzle_id: str, strategy: Strategy, llm: LLM) -> tuple[Puzzle, list[Play], list[Article]]:
    """News -> puzzle -> three plays."""
    articles = fetch_news(news_date, llm)
    puzzle_path = DATA_DIR / "puzzles" / f"{puzzle_id}.json"
    plays_path = DATA_DIR / "player_results" / f"{puzzle_id}.json"
    if puzzle_path.exists():
        puzzle = Puzzle.model_validate(load_json(puzzle_path))
    else:
        cache = DATA_DIR / "candidate_words" / f"{puzzle_id}.json"
        puzzle = CreatorAgent(llm, strategy).generate(articles, news_date, puzzle_id, cache)
        save_json(puzzle_path, puzzle.model_dump())
    if plays_path.exists():
        plays = [Play.model_validate(p) for p in load_json(plays_path)]
    else:
        plays = run_all_personas(puzzle, articles, llm)
        save_json(plays_path, [p.model_dump() for p in plays])
    if errors := official_errors(export_puzzle(puzzle, plays)):
        raise PuzzleError(f"{puzzle_id} fails check_puzzle.py: {errors}")
    return puzzle, plays, articles
