"""The creator's learned picture of its players: P(persona solves word).

A small logistic regression with a Gaussian prior, refitted on all observed plays after every
round. With 24 observations a round, the prior keeps the weights from chasing noise.
"""
from __future__ import annotations

import math

from pydantic import BaseModel

from app.models import Candidate, Level
from app.player.personas import Persona

FEATURES = (
    "base",              # everyone, every word
    "own_topic",         # the persona reads this category in full
    "seen_in_headline",  # not its topic, but the answer is printed in the headline it saw
    "clue_hardness",     # easy -1, medium 0, hard +1
    "proper_name",
    "familiarity",       # 1..5 scaled to -1..1
    "crossed_letters",   # share of letters given by crossing words
    "sports_fan",
    "entertainment_fan",
)
HARDNESS = {"easy": -1.0, "medium": 0.0, "hard": 1.0}
# Before any play the creator assumes every word is solved at the target rate, 5.5 in 8.
PRIOR_MEAN = [math.log(5.5 / 2.5)] + [0.0] * (len(FEATURES) - 1)
PRIOR_PRECISION = 0.5
WEIGHT_LIMIT = 6.0


def featurise(word: Candidate, level: Level, crossed: float, persona: Persona) -> list[float]:
    own = word.category in persona.full_access
    return [
        1.0, float(own), float(not own and word.in_headline), HARDNESS[level], float(word.proper),
        (word.familiarity - 3) / 2, crossed,
        float(persona.name == "sports_fan"), float(persona.name == "entertainment_fan"),
    ]


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, x))))


class PlayerModel(BaseModel):
    weights: list[float] = list(PRIOR_MEAN)

    def predict(self, features: list[float]) -> float:
        return sigmoid(sum(w * x for w, x in zip(self.weights, features)))

    def probability(self, word: Candidate, level: Level, crossed: float, persona: Persona) -> float:
        return self.predict(featurise(word, level, crossed, persona))

    def named(self) -> dict[str, float]:
        return {name: round(w, 3) for name, w in zip(FEATURES, self.weights)}


def fit(rows: list[tuple[list[float], bool]]) -> PlayerModel:
    """Maximum a posteriori weights by Newton's method (the objective is convex)."""
    size = len(FEATURES)
    weights = list(PRIOR_MEAN)
    for _ in range(50):
        gradient = [PRIOR_PRECISION * (m - w) for m, w in zip(PRIOR_MEAN, weights)]
        hessian = [[PRIOR_PRECISION * (i == j) for j in range(size)] for i in range(size)]
        for x, solved in rows:
            p = sigmoid(sum(w * v for w, v in zip(weights, x)))
            for i in range(size):
                gradient[i] += (solved - p) * x[i]
                for j in range(size):
                    hessian[i][j] += p * (1 - p) * x[i] * x[j]
        step = _solve(hessian, gradient)
        weights = [w + s for w, s in zip(weights, step)]
        if max(map(abs, step)) < 1e-8:
            break
    return PlayerModel(weights=[max(-WEIGHT_LIMIT, min(WEIGHT_LIMIT, w)) for w in weights])


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting."""
    n = len(vector)
    rows = [row[:] + [v] for row, v in zip(matrix, vector)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(rows[r][i]))
        rows[i], rows[pivot] = rows[pivot], rows[i]
        for r in range(i + 1, n):
            factor = rows[r][i] / rows[i][i]
            rows[r] = [a - factor * b for a, b in zip(rows[r], rows[i])]
    out = [0.0] * n
    for i in reversed(range(n)):
        out[i] = (rows[i][n] - sum(rows[i][j] * out[j] for j in range(i + 1, n))) / rows[i][i]
    return out
