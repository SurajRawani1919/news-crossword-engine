import random

import pytest

from app.creator.candidate_ranker import PuzzlePlanner, expected_loss
from app.creator.crossword_builder import (Board, Placement, build_layout, is_connected, number_words, to_grid,
                                           vary_layout)
from app.learning.player_model import FEATURES, PlayerModel
from app.player.personas import load_personas
from app.validation.grid_validator import find_entries, grid_errors
from tests.conftest import WORDS

ANSWERS = [w for words in WORDS.values() for w in words]


def as_listed(layout):
    return {i: ("down" if p.down else "across", p.row + 1, p.col + 1, p.answer) for i, p in number_words(layout)}


@pytest.mark.parametrize("seed", range(40))
def test_random_layouts_obey_every_rule(seed):
    rng = random.Random(seed)
    layout = build_layout(ANSWERS, rng)
    for candidate in (layout, vary_layout(layout, ANSWERS, rng)):
        if candidate is None:
            continue
        assert len(candidate) == 8 and is_connected(candidate)
        grid = to_grid(candidate)
        assert grid_errors(grid) == []
        assert find_entries(grid) == as_listed(candidate)  # no accidental extra words, right numbering


def test_illegal_placements():
    board = Board((Placement("ACTOR", 4, 2, False),))
    assert board.crossings(Placement("TRAILER", 4, 4, True)) == -1  # runs off the board
    assert board.crossings(Placement("TREATY", 3, 4, True)) == -1  # letters disagree
    assert board.crossings(Placement("ALBUM", 5, 2, False)) == -1  # lies alongside
    assert board.crossings(Placement("ORB", 4, 5, False)) == -1  # overlaps in the same direction
    assert board.crossings(Placement("MEDAL", 0, 2, True)) == -1  # touches end to end
    assert board.crossings(Placement("TREE", 4, 4, True)) == 1


def test_adding_and_removing_a_word_restores_the_board():
    board = Board((Placement("ACTOR", 4, 2, False),))
    before = dict(board.letters)
    board.add(Placement("TREE", 4, 4, True))
    board.pop()
    assert board.letters == before


def test_never_returns_fewer_than_eight_words():
    assert build_layout(ANSWERS[:7], random.Random(1)) is None
    assert build_layout(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"], random.Random(1)) is None


def test_expected_loss():
    assert expected_loss([1.0] * 5 + [0.0] * 3, 5.5) == pytest.approx(0.25)
    assert expected_loss([0.5] * 8, 5.5) == pytest.approx(1.5**2 + 2)


def test_planner_is_reproducible_and_steers_to_target(candidates):
    personas = list(load_personas().values())
    weights = [0.0] * len(FEATURES)
    weights[FEATURES.index("base")], weights[FEATURES.index("own_topic")] = -0.5, 4.0
    weights[FEATURES.index("seen_in_headline")], weights[FEATURES.index("clue_hardness")] = 2.0, -1.0
    model = PlayerModel(weights=weights)
    runs = [PuzzlePlanner(candidates, model, personas, seed=5).plan(300) for _ in range(2)]
    assert runs[0] == runs[1]
    assert all(4.8 <= p <= 6.2 for p in runs[0].predicted.values())
