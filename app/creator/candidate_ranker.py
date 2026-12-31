"""Search layouts and clue levels for the puzzle the learned model expects to land on target."""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

from app.config import load_settings
from app.creator.crossword_builder import Placement, build_layout, crossed_share, vary_layout
from app.learning.player_model import PlayerModel
from app.models import Candidate, Level, export_topic
from app.player.personas import Persona

RESTARTS = 60


@dataclass
class Plan:
    layout: tuple[Placement, ...]
    levels: dict[str, Level]
    score: float
    predicted: dict[str, float] = field(default_factory=dict)


def expected_loss(probabilities: list[float], centre: float) -> float:
    """E[(solved - centre)^2] when words are solved independently: squared bias plus variance."""
    mean = sum(probabilities)
    return (mean - centre) ** 2 + sum(p * (1 - p) for p in probabilities)


class PuzzlePlanner:
    def __init__(self, candidates: list[Candidate], model: PlayerModel, personas: list[Persona], seed: int) -> None:
        self.by_answer = {c.answer: c for c in candidates}
        self.model, self.personas = model, personas
        self.rng = random.Random(seed)
        self.centre = load_settings()["target"]["centre"]

    def plan(self, iterations: int) -> Plan | None:
        """Backtracking restarts for variety, then keep-if-better swaps around the best layout."""
        answers = list(self.by_answer)
        best: Plan | None = None
        for step in range(iterations):
            restart = best is None or step < min(RESTARTS, iterations // 5)
            layout = build_layout(answers, self.rng) if restart else vary_layout(best.layout, answers, self.rng)
            if layout is None:
                if best is None:
                    return None
                continue
            plan = self._choose_levels(layout)
            if best is None or plan.score < best.score:
                best = plan
        return best

    def _choose_levels(self, layout: tuple[Placement, ...]) -> Plan:
        """Start from random clue levels and improve one word at a time.

        An untrained model rates all levels alike, so in round one the random start stands.
        """
        words = [self.by_answer[p.answer] for p in layout]
        crossed = crossed_share(layout)
        table = [
            {lv: [self.model.probability(w, lv, crossed[w.answer], p) for p in self.personas] for lv in w.clues}
            for w in words
        ]
        levels = [self.rng.choice(sorted(row)) for row in table]

        def loss(choice: list[Level]) -> float:
            rows = [table[i][lv] for i, lv in enumerate(choice)]
            by_persona = [expected_loss([r[k] for r in rows], self.centre) for k in range(len(self.personas))]
            unfair = sum(max(r) < 0.5 for r in rows)  # a word nobody is likely to get is no fun
            return sum(by_persona) / len(by_persona) + 0.6 * unfair

        current = loss(levels)
        for _ in range(2):
            for i, row in enumerate(table):
                for level in row:
                    trial = levels[:i] + [level] + levels[i + 1:]
                    if (value := loss(trial)) < current - 1e-9:
                        levels, current = trial, value
        predicted = {p.name: round(sum(table[i][lv][k] for i, lv in enumerate(levels)), 2)
                     for k, p in enumerate(self.personas)}
        return Plan(layout, {w.answer: lv for w, lv in zip(words, levels)},
                    current + self._enjoyment_penalty(words), predicted)

    @staticmethod
    def _enjoyment_penalty(words: list[Candidate]) -> float:
        """Puzzle quality that has nothing to do with difficulty: topic balance, variety, clue quality."""
        topics = Counter(export_topic(w.category) for w in words)
        missing = sum(max(0, 2 - topics[t]) for t in ("sports", "entertainment", "current_affairs"))
        repeats = len(words) - len({w.article_id for w in words})
        quality = sum(5 - w.quality for w in words) / len(words)
        obscure = sum(w.familiarity <= 1 for w in words)
        return 0.5 * missing + 0.4 * repeats + 0.5 * quality + 0.4 * obscure
