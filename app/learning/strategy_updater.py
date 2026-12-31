"""Update the creator from play results: refit the model, adjust supply, revise clue lessons."""
from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from app.config import load_settings
from app.learning.learning_repository import Strategy
from app.learning.player_model import fit
from app.llm.llm_client import LLM
from app.llm.prompt_templates import render

SHARE_LIMITS = (0.25, 0.8)
SHARE_STEP = 0.1
MAX_GUIDELINES = 5
ROLLBACK_MARGIN = 2.0


class Reflection(BaseModel):
    analysis: str
    guidelines: list[str]


def next_headline_share(share: float, solved: list[float]) -> float:
    """Ask for more headline words when puzzles run hard, fewer when easy. Bounded small steps."""
    mean = sum(solved) / len(solved)
    target = load_settings()["target"]
    if mean < target["low"]:
        share += SHARE_STEP
    elif mean > target["high"]:
        share -= SHARE_STEP
    return round(min(SHARE_LIMITS[1], max(SHARE_LIMITS[0], share)), 2)


def should_roll_back(loss: float, history: list[dict[str, Any]], guidelines: list[str]) -> list[str] | None:
    """If this round did clearly worse than an earlier one that used other lessons, return the earlier lessons."""
    if not history:
        return None
    best = min(history, key=lambda e: e["feedback"]["loss"])
    earlier = best["previous_strategy"]["guidelines"]
    if earlier and earlier != guidelines and loss > best["feedback"]["loss"] + ROLLBACK_MARGIN:
        return earlier
    return None


def update_strategy(
    old: Strategy, all_rows: list[dict[str, Any]], round_rows: list[dict[str, Any]],
    feedback: dict[str, Any], history: list[dict[str, Any]], llm: LLM,
) -> tuple[Strategy, str, list[str]]:
    """Return the new strategy, the LLM's analysis, and a plain-language list of changes."""
    model = fit([(r["features"], r["solved"]) for r in all_rows])
    share = next_headline_share(old.headline_share, [p["mean_solved"] for p in feedback["personas"].values()])
    reflection = _reflect(old, round_rows, llm)
    guidelines = [g.strip()[:250] for g in reflection.guidelines if g.strip()][:MAX_GUIDELINES]
    changes = [f"Refitted player model on {len(all_rows)} results (game x persona x word)"]
    before, after = old.player_model.named(), model.named()
    moved = sorted(after, key=lambda k: -abs(after[k] - before[k]))[:4]
    changes += [f"{k}: {before[k]:+.2f} -> {after[k]:+.2f}" for k in moved if abs(after[k] - before[k]) >= 0.05]
    if share != old.headline_share:
        changes.append(f"Share of headline words requested: {old.headline_share} -> {share}")
    if (restored := should_roll_back(feedback["loss"], history, old.guidelines)) is not None:
        guidelines = restored
        changes.append("Clue lessons rolled back to those of the best earlier round")
    else:
        changes += [f"New clue lesson: {g}" for g in guidelines if g not in old.guidelines]
        changes += [f"Dropped clue lesson: {g}" for g in old.guidelines if g not in guidelines]
    new = Strategy(version=old.version + 1, trained_rounds=old.trained_rounds + 1, player_model=model,
                   headline_share=share, guidelines=guidelines)
    return new, reflection.analysis, changes


def _reflect(old: Strategy, rows: list[dict[str, Any]], llm: LLM) -> Reflection:
    cfg = load_settings()["llm"]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((r["word"], r["persona"]), []).append(r)
    shown = ("persona", "answer", "clue", "level", "topic", "own_topic", "in_headline")
    results = "\n".join(json.dumps({
        **{k: g[0][k] for k in shown}, "solved": f"{sum(r['solved'] for r in g)} of {len(g)} games",
        "misses": [r["guess"] for r in g if not r["solved"]],
    }, ensure_ascii=False) for g in grouped.values())
    return llm.ask(
        "You are a crossword setter learning from how people play your puzzles. Reply with JSON only.",
        render("feedback_analysis",
               results=results,
               guidelines="\n".join(f"- {g}" for g in old.guidelines) or "(none yet)"),
        Reflection, cfg["creator_model"], cfg["creator_effort"],
    )
