"""Crossword layouts as a constraint-satisfaction problem, solved by backtracking.

The rules enforced on every placement are the ones that make check_puzzle.py pass: words stay
on the board, crossing letters agree, and no two words touch except where they cross. So every
run of letters on the board is one of the eight words.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

SIZE = 9
WORDS = 8
BRANCHES = 12  # words tried at each step before backing up
Cell = tuple[int, int]


@dataclass(frozen=True)
class Placement:
    answer: str
    row: int  # 0-based
    col: int
    down: bool

    def cells(self) -> list[Cell]:
        return [(self.row + i, self.col) if self.down else (self.row, self.col + i) for i in range(len(self.answer))]


class Board:
    """Letters on the grid plus the directions already running through each cell."""

    def __init__(self, placements: tuple[Placement, ...] = ()) -> None:
        self.placements: list[Placement] = []
        self.letters: dict[Cell, str] = {}
        self.uses: dict[Cell, list[bool]] = {}
        for placement in placements:
            self.add(placement)

    def add(self, p: Placement) -> None:
        self.placements.append(p)
        for cell, letter in zip(p.cells(), p.answer):
            self.letters[cell] = letter
            self.uses.setdefault(cell, []).append(p.down)

    def pop(self) -> None:
        p = self.placements.pop()
        for cell in p.cells():
            self.uses[cell].remove(p.down)
            if not self.uses[cell]:
                del self.uses[cell], self.letters[cell]

    def crossings(self, p: Placement) -> int:
        """Number of crossings p would make, or -1 when p breaks a rule."""
        cells = p.cells()
        if min(p.row, p.col) < 0 or max(cells[-1]) >= SIZE:
            return -1
        dr, dc = (1, 0) if p.down else (0, 1)
        last_row, last_col = cells[-1]
        if (p.row - dr, p.col - dc) in self.letters or (last_row + dr, last_col + dc) in self.letters:
            return -1
        crossed = 0
        for (r, c), letter in zip(cells, p.answer):
            present = self.letters.get((r, c))
            if present is None:
                if (r + dc, c + dr) in self.letters or (r - dc, c - dr) in self.letters:
                    return -1
            elif present != letter or p.down in self.uses[(r, c)]:
                return -1
            else:
                crossed += 1
        return crossed

    def options(self, answer: str) -> list[tuple[int, Placement]]:
        """Every legal placement of answer that crosses the board, with its crossing count."""
        found = {}
        for (r, c), letter in self.letters.items():
            for i, ch in enumerate(answer):
                if ch == letter:
                    for down in (True, False):
                        start = r - i if down else c - i
                        if down in self.uses[(r, c)] or start < 0 or start + len(answer) > SIZE:
                            continue  # cheap tests first: this runs millions of times
                        p = Placement(answer, r - i if down else r, c if down else c - i, down)
                        if p not in found and (n := self.crossings(p)) > 0:
                            found[p] = n
        return [(n, p) for p, n in found.items()]


def extend(board: Board, pool: list[str], rng: random.Random, budget: int = 25) -> bool:
    """Backtrack until board holds eight words from pool; False if the step budget runs out.

    The budget is small on purpose: a poor start is cheaper to abandon than to search to the end.
    """
    steps = [budget]

    def place(remaining: list[str]) -> bool:
        if len(board.placements) == WORDS:
            return True
        for i, answer in enumerate(remaining[:BRANCHES]):
            if steps[0] <= 0:
                return False
            options = board.options(answer)
            rng.shuffle(options)
            options.sort(key=lambda o: -o[0])  # more crossings first; ties stay random
            for _, placement in options[:2]:
                steps[0] -= 1
                board.add(placement)
                if place(remaining[i + 1:] + remaining[:i]):
                    return True
                board.pop()
        return False

    return place(pool)


def build_layout(answers: list[str], rng: random.Random, tries: int = 100) -> tuple[Placement, ...] | None:
    """One random valid eight-word layout, or None after all tries fail."""
    for _ in range(tries):
        pool = rng.sample(answers, len(answers))
        first = pool.pop(max(range(min(5, len(pool))), key=lambda i: len(pool[i])))
        down = rng.random() < 0.5
        offset, slack = rng.randint(2, 6), rng.randint(0, SIZE - len(first))
        board = Board((Placement(first, slack, offset, True) if down else Placement(first, offset, slack, False),))
        if extend(board, pool, rng):
            return tuple(board.placements)
    return None


def is_connected(placements: tuple[Placement, ...]) -> bool:
    """Breadth-first search over words that share a cell."""
    if not placements:
        return True
    cells = [set(p.cells()) for p in placements]
    seen, queue = {0}, [0]
    while queue:
        current = queue.pop(0)
        for other in range(len(cells)):
            if other not in seen and cells[current] & cells[other]:
                seen.add(other)
                queue.append(other)
    return len(seen) == len(placements)


def vary_layout(layout: tuple[Placement, ...], answers: list[str], rng: random.Random) -> tuple[Placement, ...] | None:
    """Take out one to three words and refill with others: a neighbour for local search."""
    kept = tuple(rng.sample(layout, WORDS - rng.randint(1, 3)))
    if not is_connected(kept):
        return None
    used = {p.answer for p in kept}
    pool = [a for a in answers if a not in used]
    rng.shuffle(pool)
    board = Board(kept)
    return tuple(board.placements) if extend(board, pool, rng, budget=60) else None


def to_grid(layout: tuple[Placement, ...]) -> list[str]:
    letters = Board(layout).letters
    return ["".join(letters.get((r, c), "#") for c in range(SIZE)) for r in range(SIZE)]


def number_words(layout: tuple[Placement, ...]) -> list[tuple[str, Placement]]:
    """Standard numbering: left to right, top to bottom, one number per starting cell."""
    starts = sorted({(p.row, p.col) for p in layout})
    numbers = {cell: i + 1 for i, cell in enumerate(starts)}
    named = [(f"{numbers[(p.row, p.col)]}{'D' if p.down else 'A'}", p) for p in layout]
    return sorted(named, key=lambda item: (numbers[(item[1].row, item[1].col)], item[1].down))


def crossed_share(layout: tuple[Placement, ...]) -> dict[str, float]:
    """For each answer, the share of its letters that another word also gives."""
    uses = Board(layout).uses
    return {p.answer: sum(len(uses[c]) > 1 for c in p.cells()) / len(p.answer) for p in layout}
