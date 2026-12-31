import json

import pytest

from app.config import ROOT
from app.models import Play
from app.validation.grid_validator import find_entries, grid_errors
from app.validation.puzzle_validator import PuzzleError, export_puzzle, official_errors, validate_puzzle

SAMPLE = json.loads((ROOT / "tests/fixtures/sample_puzzle.json").read_text(encoding="utf-8"))


def test_supplied_sample_agrees_with_our_validator():
    assert official_errors(SAMPLE) == []
    assert grid_errors(SAMPLE["grid"]) == []
    listed = {w["id"]: (w["direction"], w["row"], w["col"], w["answer"]) for w in SAMPLE["words"]}
    assert find_entries(SAMPLE["grid"]) == listed


def test_bad_grids():
    assert grid_errors(["#" * 9] * 8)
    assert grid_errors(["ABC######"] + ["#" * 9] * 7 + ["######XYZ"]) == ["words are not all connected"]


def test_valid_puzzle_passes(puzzle, articles):
    validate_puzzle(puzzle, articles)


@pytest.mark.parametrize("damage", ["grid", "id", "word", "source", "date"])
def test_damaged_puzzles_are_refused(puzzle, articles, damage):
    if damage == "grid":
        row = next(i for i, r in enumerate(puzzle.grid) if set(r) != {"#"})
        puzzle.grid[row] = "#" * 9
    elif damage == "id":
        puzzle.words[0].id = "9A"
    elif damage == "word":
        puzzle.words.pop()
    elif damage == "source":
        puzzle.words[0].candidate.source.url = "https://example.com/invented"
    else:
        puzzle.news_date = "2026-12-21"
    with pytest.raises(PuzzleError):
        validate_puzzle(puzzle, articles)


def test_export_matches_sample_schema(puzzle):
    plays = [Play(persona=p, attempts=[], gave_up=False, words_solved=0)
             for p in ("sports_fan", "entertainment_fan", "current_affairs_fan")]
    data = export_puzzle(puzzle, plays)
    assert official_errors(data) == []
    assert data.keys() == SAMPLE.keys()
    assert data["words"][0].keys() == SAMPLE["words"][0].keys()
    assert data["words"][0]["source"].keys() == SAMPLE["words"][0]["source"].keys()
    assert data["plays"][0].keys() == SAMPLE["plays"][0].keys()
    assert {w["topic"] for w in data["words"]} <= {"sports", "entertainment", "current_affairs", "other"}
