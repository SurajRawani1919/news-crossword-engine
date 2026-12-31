"""Data models shared between modules."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["sports", "entertainment", "politics", "business", "tech", "other"]
Level = Literal["easy", "medium", "hard"]
LEVELS: tuple[Level, ...] = ("easy", "medium", "hard")
CURRENT_AFFAIRS = {"politics", "business", "tech"}


def export_topic(category: str) -> str:
    """Map an internal category to the four topics check_puzzle.py accepts."""
    return "current_affairs" if category in CURRENT_AFFAIRS else category


class Article(BaseModel):
    id: str = ""
    title: str
    content: str
    url: str
    category: Category
    published_date: str
    source: str = ""


class Source(BaseModel):
    title: str
    url: str
    published_date: str


class Candidate(BaseModel):
    """A validated answer with a clue per difficulty level. Creator-side only."""

    answer: str
    article_id: str
    category: Category
    evidence: str
    in_headline: bool
    proper: bool = False
    familiarity: int = 3
    quality: float = 4.0
    clues: dict[Level, str] = Field(default_factory=dict)
    access: dict[Level, float] = Field(default_factory=dict)  # blind test-solve hit rate
    source: Source


class PlacedWord(BaseModel):
    id: str
    direction: Literal["across", "down"]
    row: int
    col: int
    answer: str
    clue: str
    level: Level
    candidate: Candidate


class Puzzle(BaseModel):
    """Full puzzle, answers included. Never handed to a player."""

    puzzle_id: str
    news_date: str
    grid: list[str]
    words: list[PlacedWord]
    predicted: dict[str, float] = Field(default_factory=dict)


class ClueView(BaseModel):
    id: str
    direction: str
    row: int
    col: int
    length: int
    clue: str


class PlayerView(BaseModel):
    """Everything a player may know about a puzzle: shape and clues, no answers."""

    open_cells: list[str]  # "." is a white cell, "#" is a block
    clues: list[ClueView]


class Attempt(BaseModel):
    word: str
    guess: str


class Play(BaseModel):
    persona: str
    attempts: list[Attempt]
    gave_up: bool
    words_solved: int
