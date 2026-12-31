"""Create one puzzle and have it played, saving each stage so a stopped run can resume."""
from __future__ import annotations

from app.config import DATA_DIR
from app.creator.creator_agent import CreatorAgent
from app.learning.learning_repository import Strategy
from app.llm.llm_client import LLM
from app.models import Play, Puzzle
from app.news.news_repository import fetch_news
from app.player.persona_manager import play_games
from app.storage.json_repository import load_json, save_json
from app.validation.puzzle_validator import PuzzleError, export_puzzle, official_errors


def run_puzzle(news_date: str, puzzle_id: str, strategy: Strategy, llm: LLM, games: int = 1,
               variant: int = 0) -> tuple[Puzzle, list[list[Play]]]:
    """News -> puzzle -> games. Each game is one play by each persona; the first is the official one."""
    articles = fetch_news(news_date, llm)
    name = f"{puzzle_id}-v{variant}" if variant else puzzle_id
    puzzle_path = DATA_DIR / "puzzles" / f"{name}.json"
    plays_path = DATA_DIR / "player_results" / f"{name}.json"
    if puzzle_path.exists():
        puzzle = Puzzle.model_validate(load_json(puzzle_path))
    else:
        cache = DATA_DIR / "candidate_words" / f"{puzzle_id}.json"
        puzzle = CreatorAgent(llm, strategy).generate(articles, news_date, name, cache, variant)
        save_json(puzzle_path, puzzle.model_dump())
    played = [[Play.model_validate(p) for p in g] for g in load_json(plays_path)] if plays_path.exists() else []
    if len(played) < games:
        played += play_games(puzzle, articles, llm, games - len(played))  # earlier games are always kept
        save_json(plays_path, [[p.model_dump() for p in g] for g in played])
    for game in played:
        if errors := official_errors(export_puzzle(puzzle, game)):
            raise PuzzleError(f"{name} fails check_puzzle.py: {errors}")
    return puzzle, played
