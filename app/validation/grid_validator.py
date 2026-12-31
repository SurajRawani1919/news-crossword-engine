"""Grid checks written independently of the builder, so a builder bug can not hide itself."""
from __future__ import annotations

import re

SIZE = 9


def find_entries(grid: list[str]) -> dict[str, tuple[str, int, int, str]]:
    """Every run of two or more letters: id -> (direction, row, col, letters), 1-based."""
    def at(r: int, c: int) -> str:
        return grid[r][c] if 0 <= r < SIZE and 0 <= c < SIZE else "#"

    entries, number = {}, 0
    for r in range(SIZE):
        for c in range(SIZE):
            if at(r, c) == "#":
                continue
            across = at(r, c - 1) == "#" and at(r, c + 1) != "#"
            down = at(r - 1, c) == "#" and at(r + 1, c) != "#"
            number += across or down
            if across:
                entries[f"{number}A"] = ("across", r + 1, c + 1, grid[r][c:].split("#")[0])
            if down:
                column = "".join(grid[i][c] for i in range(r, SIZE))
                entries[f"{number}D"] = ("down", r + 1, c + 1, column.split("#")[0])
    return entries


def is_connected(grid: list[str]) -> bool:
    """Depth-first search from one letter must reach every letter."""
    cells = {(r, c) for r, row in enumerate(grid) for c, ch in enumerate(row) if ch != "#"}
    stack = [next(iter(cells))] if cells else []
    seen: set[tuple[int, int]] = set()
    while stack:
        cell = stack.pop()
        if cell in cells and cell not in seen:
            seen.add(cell)
            r, c = cell
            stack += [(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
    return bool(cells) and seen == cells


def grid_errors(grid: list[str]) -> list[str]:
    if len(grid) != SIZE or any(not re.fullmatch(r"[A-Z#]{9}", row) for row in grid):
        return ["grid is not 9 rows of 9 cells"]
    return [] if is_connected(grid) else ["words are not all connected"]
