"""Read what the players did. Uses only recorded plays, never the players' internals."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from app.learning.learning_metrics import games_loss, scores, verdict
from app.learning.player_model import featurise
from app.models import Play, Puzzle, export_topic
from app.player.personas import load_personas


def observations(puzzle: Puzzle, games: list[list[Play]]) -> list[dict[str, Any]]:
    """One row per game, persona and word. A word never tried because the player gave up counts as unsolved."""
    personas = load_personas()
    rows = []
    for number, plays in enumerate(games, 1):
        for play in plays:
            guesses = {a.word: a.guess for a in play.attempts}
            persona = personas[play.persona]
            for w in puzzle.words:
                guess = guesses.get(w.id)
                rows.append({
                    "game": number, "persona": play.persona, "word": w.id, "answer": w.answer, "clue": w.clue,
                    "level": w.level, "topic": export_topic(w.candidate.category),
                    "in_headline": w.candidate.in_headline, "test_solve_rate": w.candidate.access.get(w.level),
                    "own_topic": w.candidate.category in persona.full_access,
                    "guess": guess, "tried": guess is not None, "solved": guess == w.answer,
                    "features": featurise(w.candidate, w.level, persona),
                })
    return rows


def _rate(rows: list[dict[str, Any]], key: str) -> dict[str, str]:
    groups: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row["solved"])
    return {k: f"{sum(v)}/{len(v)}" for k, v in sorted(groups.items())}


def longest_miss_streak(play: Play, answers: dict[str, str]) -> int:
    streak = longest = 0
    for attempt in play.attempts:
        streak = 0 if attempt.guess == answers[attempt.word] else streak + 1
        longest = max(longest, streak)
    return longest


def analyse(puzzle: Puzzle, games: list[list[Play]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-persona and per-clue analysis of one round."""
    answers = {w.id: w.answer for w in puzzle.words}
    rate = {w.id: [r["solved"] for r in rows if r["word"] == w.id] for w in puzzle.words}

    def describe(low: float, high: float) -> list[dict[str, Any]]:
        return [{"word": w.id, "answer": w.answer, "clue": w.clue, "level": w.level,
                 "topic": export_topic(w.candidate.category), "in_headline": w.candidate.in_headline,
                 "solved": f"{sum(rate[w.id])}/{len(rate[w.id])}"}
                for w in puzzle.words if low <= sum(rate[w.id]) / len(rate[w.id]) <= high]

    personas = {}
    for persona, solved in scores(games).items():
        mine = [r for r in rows if r["persona"] == persona]
        plays = [p for g in games for p in g if p.persona == persona]
        mean = round(sum(solved) / len(solved), 2)
        personas[persona] = {
            "words_solved": solved, "mean_solved": mean, "predicted": puzzle.predicted.get(persona),
            "verdict": verdict(mean), "gave_up": [p.gave_up for p in plays],
            "wrong_guesses": sum(r["tried"] and not r["solved"] and bool(r["guess"]) for r in mine),
            "blank_guesses": sum(r["guess"] == "" for r in mine),
            "not_attempted": sorted({r["word"] for r in mine if not r["tried"]}),
            "longest_miss_streak": max(longest_miss_streak(p, answers) for p in plays), "by_topic": _rate(mine, "topic"),
        }
    others = [r for r in rows if not r["own_topic"]]
    return {
        "loss": games_loss(games),
        "personas_on_target": sum(p["verdict"] == "on target" for p in personas.values()),
        "personas": personas,
        "difficult_clues": describe(0, 0.4),
        "easy_clues": describe(1, 1),
        "failed_guesses": [{k: r[k] for k in ("game", "persona", "word", "answer", "guess")}
                           for r in rows if r["tried"] and not r["solved"]],
        "solve_rates": {
            "own_topic": _rate([r for r in rows if r["own_topic"]], "own_topic").get("True", "0/0"),
            "other_topic_by_headline": _rate(others, "in_headline"),
            "other_topic_by_test_solve_rate": _rate(others, "test_solve_rate"),
            "by_clue_level": _rate(rows, "level"),
        },
    }
