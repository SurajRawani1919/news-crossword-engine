"""Command-line interface."""
from __future__ import annotations

import argparse
import sys
from datetime import date

from app.config import load_settings
from app.creator.creator_agent import CreatorError
from app.learning.learning_repository import rollback, start_fresh
from app.llm.llm_client import LLMError, create_client
from app.llm.response_parser import LLMResponseError
from app.news.news_fetcher import NewsError
from app.orchestration.pipeline import PipelineError, run_control, run_evaluation, run_training, validate_files
from app.orchestration.report import build_report
from app.utils.date_utils import today
from app.utils.logger import get_logger, setup_logging
from app.validation.puzzle_validator import PuzzleError

log = get_logger("crossword")
EXPECTED = (NewsError, LLMError, LLMResponseError, CreatorError, PuzzleError, PipelineError, FileNotFoundError)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Self-improving news crossword engine")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="run the self-improvement rounds")
    train.add_argument("--rounds", type=int, default=5)
    train.add_argument("--fresh", action="store_true", help="archive the previous run and start untrained")
    evaluate = commands.add_parser("evaluate", help="make the final puzzles from unseen days")
    evaluate.add_argument("--puzzles", type=int, default=3)
    for command in (train, evaluate):
        command.add_argument("--submission-date", type=date.fromisoformat, metavar="YYYY-MM-DD",
                             help="default: today in India; the last final puzzle uses the day before")
    control = commands.add_parser("control", help="compare with an untrained creator on the final days")
    control.add_argument("--puzzles", type=int, default=4, help="puzzles per day for each creator")
    control.add_argument("--games", type=int, default=3, help="games per puzzle")
    commands.add_parser("validate", help="run check_puzzle.py over every puzzle")
    commands.add_parser("report", help="write docs/results.md")
    back = commands.add_parser("rollback", help="restore a saved creator strategy")
    back.add_argument("version", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging()
    try:
        return run(args)
    except EXPECTED as error:
        log.error("%s: %s", type(error).__name__, error)
        return 1


def run(args: argparse.Namespace) -> int:
    if args.command == "validate":
        results = validate_files()
        for name, errors in results.items():
            print("FAIL" if errors else "PASS", name, *errors)
        if not results:
            print("No puzzles yet. Run train and evaluate first.")
        return int(not results or any(results.values()))
    if args.command == "report":
        print(build_report())
        return 0
    if args.command == "rollback":
        print(f"Strategy is now v{rollback(args.version).version}")
        return 0

    llm = create_client()
    if args.command == "control":
        result = run_control(llm, args.puzzles, args.games)
    else:
        submission = args.submission_date or today(load_settings()["news"]["timezone"])
        if args.command == "train":
            if args.fresh:
                start_fresh()
            result = {f"round {e['round']}": e["words_solved"] for e in run_training(args.rounds, submission, llm)}
        else:
            result = run_evaluation(args.puzzles, submission, llm)
    for name, value in result.items():
        print(name, value)
    log.info("%d LLM calls, list-price cost $%.2f", llm.calls, llm.cost_usd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
