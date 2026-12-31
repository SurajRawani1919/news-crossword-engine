"""Read what the players did. Uses only recorded plays, never the players' internals."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from app.learning.learning_metrics import difficulty_loss, in_target, verdict
from app.learning.player_model import featurise
from app.models import Play, Puzzle, export_topic
from app.player.personas import load_personas


def observations(puzzle: Puzzle, plays: list[Play]) -> list[dict[str, Any]]:
    """One row per persona and word. A word never tried because the player gave up counts as unsolved."""
    personas = load_personas()
    rows = []
    for play in plays:
        guesses = {a.word: a.guess for a in play.attempts}
        persona = personas[play.persona]
        for w in puzzle.words:
            guess = guesses.get(w.id)
            rows.append({
                "persona": play.persona, "word": w.id, "answer": w.answer, "clue": w.clue, "level": w.level,
                "topic": export_topic(w.candidate.category), "in_headline": w.candidate.in_headline,
                "own_topic": w.candidate.category in persona.full_access,
                "guess": guess, "tried": guess is not None, "solved": guess == w.answer,
                "features": featurise(w.candidate, w.level, w.crossed, persona),
            })
    return rows


def _rate(rows: list[dict[str, Any]], key: str) -> dict[str, str]:
    groups: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row["solved"])
    return {k: f"{sum(v)}/{len(v)}" for k, v in sorted(groups.items())}


def analyse(puzzle: Puzzle, plays: list[Play], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-persona and per-clue analysis of one round."""
    solvers = {w.id: sum(r["solved"] for r in rows if r["word"] == w.id) for w in puzzle.words}

    def describe(wanted: set[int]) -> list[dict[str, Any]]:
        return [{"word": w.id, "answer": w.answer, "clue": w.clue, "level": w.level,
                 "topic": export_topic(w.candidate.category), "in_headline": w.candidate.in_headline,
                 "solved_by": solvers[w.id]} for w in puzzle.words if solvers[w.id] in wanted]

    personas = {}
    for play in plays:
        mine = [r for r in rows if r["persona"] == play.persona]
        streak = longest = 0
        for attempt in play.attempts:
            solved = any(r["word"] == attempt.word and r["solved"] for r in mine)
            streak = 0 if solved else streak + 1
            longest = max(longest, streak)
        personas[play.persona] = {
            "words_solved": play.words_solved, "predicted": puzzle.predicted.get(play.persona),
            "verdict": verdict(play.words_solved), "gave_up": play.gave_up,
            "wrong_guesses": sum(r["tried"] and not r["solved"] and bool(r["guess"]) for r in mine),
            "blank_guesses": sum(r["guess"] == "" for r in mine),
            "not_attempted": [r["word"] for r in mine if not r["tried"]],
            "longest_miss_streak": longest, "by_topic": _rate(mine, "topic"),
        }
    others = [r for r in rows if not r["own_topic"]]
    return {
        "loss": difficulty_loss([p.words_solved for p in plays]),
        "personas_on_target": in_target(plays),
        "personas": personas,
        "difficult_clues": describe({0, 1}),
        "easy_clues": describe({3}),
        "failed_guesses": [{k: r[k] for k in ("persona", "word", "answer", "guess")}
                           for r in rows if r["tried"] and not r["solved"]],
        "solve_rates": {
            "own_topic": _rate([r for r in rows if r["own_topic"]], "own_topic").get("True", "0/0"),
            "other_topic_by_headline": _rate(others, "in_headline"),
            "by_clue_level": _rate(rows, "level"),
        },
    }
