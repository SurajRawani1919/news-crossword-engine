"""Run all three personas on the same puzzle, isolated from one another."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from app.llm.llm_client import LLM
from app.models import Article, Play, Puzzle
from app.player.answer_evaluator import AnswerEvaluator, make_player_view
from app.player.knowledge_filter import build_knowledge
from app.player.personas import load_personas
from app.player.player_agent import PlayerAgent
from app.utils.logger import get_logger

log = get_logger(__name__)


def run_all_personas(puzzle: Puzzle, articles: list[Article], llm: LLM) -> list[Play]:
    """Play the puzzle once per persona, each with a fresh agent and its own reading."""
    view, evaluator = make_player_view(puzzle), AnswerEvaluator(puzzle)
    agents = [PlayerAgent(p, build_knowledge(articles, p), llm) for p in load_personas().values()]
    with ThreadPoolExecutor(len(agents)) as pool:
        plays = list(pool.map(lambda agent: agent.play(view, evaluator.check), agents))
    for play in plays:
        guesses = ", ".join(f"{a.word}={a.guess or '-'}" for a in play.attempts)
        log.info("%s | %s solved %d/8%s | %s", puzzle.puzzle_id, play.persona, play.words_solved,
                 " (gave up)" if play.gave_up else "", guesses)
    return plays
