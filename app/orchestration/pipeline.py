"""The autonomous workflows: train, evaluate, control experiment."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Any

from app.config import DATA_DIR, LOG_DIR
from app.learning.feedback_analyzer import analyse, observations
from app.learning.learning_metrics import difficulty_loss
from app.learning.learning_repository import Strategy, load_strategy, save_strategy
from app.learning.strategy_updater import update_strategy
from app.llm.llm_client import LLM
from app.news.news_repository import fetch_news
from app.orchestration.round_manager import run_puzzle
from app.player.persona_manager import run_all_personas
from app.player.personas import player_fingerprint
from app.storage.json_repository import load_json, save_json
from app.utils.date_utils import final_dates, training_dates
from app.utils.logger import get_logger
from app.validation.puzzle_validator import export_puzzle, official_errors

log = get_logger(__name__)


class PipelineError(RuntimeError):
    """The run cannot continue as asked."""


def log_path():
    return LOG_DIR / "improvement_log.json"


def load_log() -> list[dict[str, Any]]:
    return load_json(log_path()) if log_path().exists() else []


def run_training(rounds: int, submission: date, llm: LLM) -> list[dict[str, Any]]:
    """Play and learn for the given number of rounds, resuming after the last finished one."""
    schedule_path = DATA_DIR / "training" / "schedule.json"
    if schedule_path.exists():
        dates = load_json(schedule_path)["training_dates"]
        if len(dates) != rounds:
            raise PipelineError(f"A {len(dates)}-round run is already here. Add --fresh to start again.")
    else:
        dates = training_dates(submission, rounds)
        save_json(schedule_path, {"submission_date": submission.isoformat(), "training_dates": dates,
                                  "player_fingerprint": player_fingerprint()})
    if load_json(schedule_path)["player_fingerprint"] != player_fingerprint():
        raise PipelineError("The player changed since this run started. Players must stay fixed; use --fresh.")

    with ThreadPoolExecutor(2) as pool:  # collecting news early does not touch the learning order
        list(pool.map(lambda d: fetch_news(d, llm), dates))

    entries = load_log()
    for number in range(len(entries) + 1, rounds + 1):
        news_date, strategy = dates[number - 1], load_strategy()
        if strategy.trained_rounds != number - 1:
            raise PipelineError(f"Strategy has {strategy.trained_rounds} rounds, expected {number - 1}. Use --fresh.")
        log.info("=== Round %d/%d, news of %s, strategy v%d ===", number, rounds, news_date, strategy.version)
        puzzle, plays, _ = run_puzzle(news_date, f"train-{number}", strategy, llm)
        rows = observations(puzzle, plays)
        feedback = analyse(puzzle, plays, rows)
        all_rows = [r for e in range(1, number) for r in load_json(_rows_path(e))] + rows
        new, analysis, changes = update_strategy(strategy, all_rows, rows, feedback, entries, llm)
        save_json(_rows_path(number), rows)
        save_json(DATA_DIR / "training" / f"round-{number}.json", export_puzzle(puzzle, plays))
        entries.append({
            "round": number, "news_date": news_date, "puzzle_id": puzzle.puzzle_id,
            "words_solved": {p.persona: p.words_solved for p in plays},
            "feedback": feedback, "analysis": analysis,
            "previous_strategy": strategy.summary(), "updated_strategy": new.summary(), "changes": changes,
            "player_fingerprint": player_fingerprint(),
        })
        # Log first, strategy second: the check above catches a crash between the two.
        save_json(log_path(), entries)
        save_strategy(new)
        log.info("Round %d loss %.2f, solved %s", number, feedback["loss"], entries[-1]["words_solved"])
        for change in changes:
            log.info("  change: %s", change)
    return entries


def _rows_path(number: int):
    return DATA_DIR / "training" / f"observations-{number}.json"


def run_evaluation(puzzles: int, submission: date, llm: LLM) -> dict[str, Any]:
    """Use the learned strategy, now frozen, on days it has never seen."""
    schedule_path = DATA_DIR / "training" / "schedule.json"
    if not schedule_path.exists() or len(load_log()) < len(load_json(schedule_path)["training_dates"]):
        raise PipelineError("Training is not finished. Run: python main.py train --rounds 5")
    schedule = load_json(schedule_path)
    dates = final_dates(submission, puzzles)
    if overlap := set(dates) & set(schedule["training_dates"]):
        raise PipelineError(f"Final dates must be unseen, but {sorted(overlap)} were used in training.")
    if schedule["player_fingerprint"] != player_fingerprint():
        raise PipelineError("The player changed after training.")
    manifest_path = DATA_DIR / "final" / "manifest.json"
    if manifest_path.exists() and load_json(manifest_path)["final_dates"] != dates:
        raise PipelineError("data/final holds puzzles for other dates. Move data/final, data/puzzles/final-* and "
                            "data/player_results/final-* away first, then run again.")
    strategy = load_strategy()
    save_json(manifest_path, {
        "submission_date": submission.isoformat(), "training_dates": schedule["training_dates"], "final_dates": dates,
        "overlap": [], "strategy_version": strategy.version, "player_fingerprint": player_fingerprint(),
    })

    def one(item: tuple[int, str]) -> dict[str, Any]:
        number, news_date = item
        puzzle, plays, _ = run_puzzle(news_date, f"final-{number}", strategy, llm)
        data = export_puzzle(puzzle, plays)
        save_json(DATA_DIR / "final" / f"final-{number}.json", data)
        return data

    with ThreadPoolExecutor(3) as pool:  # no learning happens here, so the order does not matter
        results = list(pool.map(one, enumerate(dates, 1)))
    return {r["puzzle_id"]: {p["persona"]: p["words_solved"] for p in r["plays"]} for r in results}


def run_control(llm: LLM, replays: int) -> dict[str, Any]:
    """Is the improvement real? Same final days, same players, but an untrained creator.

    Every puzzle, trained and untrained, is played `replays` extra times, because one play is noisy.
    The results are only reported and never used for learning.
    """
    manifest_path = DATA_DIR / "final" / "manifest.json"
    if not manifest_path.exists():
        raise PipelineError("Run the final evaluation first: python main.py evaluate")
    dates = load_json(manifest_path)["final_dates"]
    jobs = [(arm, i, d) for i, d in enumerate(dates, 1) for arm in ("final", "control")]

    def one(job: tuple[str, int, str]) -> dict[str, Any]:
        arm, number, news_date = job
        path = DATA_DIR / "control" / f"{arm}-{number}.json"
        if path.exists():
            return load_json(path)
        strategy = load_strategy() if arm == "final" else Strategy()
        puzzle, plays, articles = run_puzzle(news_date, f"{arm}-{number}", strategy, llm)
        games = [plays] + [run_all_personas(puzzle, articles, llm) for _ in range(replays)]
        solved = [{p.persona: p.words_solved for p in game} for game in games]
        result = {"arm": arm, "news_date": news_date, "solved": solved, "predicted": puzzle.predicted,
                  "losses": [difficulty_loss(list(s.values())) for s in solved]}
        save_json(path, result)
        return result

    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(one, jobs))
    summary = {}
    for arm in ("control", "final"):
        mine = [r for r in results if r["arm"] == arm]
        scores = [s for r in mine for game in r["solved"] for s in game.values()]
        summary[arm] = {
            "mean_loss": round(sum(x for r in mine for x in r["losses"]) / sum(len(r["losses"]) for r in mine), 3),
            "on_target": f"{sum(5 <= s <= 6 for s in scores)}/{len(scores)}",
            "mean_solved": round(sum(scores) / len(scores), 2),
        }
    save_json(DATA_DIR / "control" / "summary.json", summary)
    return summary


def validate_files() -> dict[str, list[str]]:
    """Run the supplied checker over every exported puzzle."""
    files = sorted((DATA_DIR / "final").glob("final-*.json")) + sorted((DATA_DIR / "training").glob("round-*.json"))
    return {str(f.relative_to(DATA_DIR.parent)): official_errors(load_json(f)) for f in files}
