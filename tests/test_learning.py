import random

import pytest

from app.learning.feedback_analyzer import analyse, observations
from app.learning.learning_metrics import difficulty_loss, verdict
from app.learning.learning_repository import Strategy, load_strategy, rollback, save_strategy
from app.learning.player_model import FEATURES, PRIOR_MEAN, PlayerModel, fit, sigmoid
from app.learning.strategy_updater import next_headline_share, should_roll_back, update_strategy
from app.models import Attempt, Play
from tests.conftest import FakeLLM


def test_loss_and_verdict():
    assert difficulty_loss([5, 6, 5]) == 0.25
    assert difficulty_loss([5, 3, 6]) == pytest.approx(2.25, abs=0.01)
    assert [verdict(s) for s in (4, 5, 6, 7)] == ["too hard", "on target", "on target", "too easy"]


def test_untrained_model_predicts_target_for_everything():
    assert 8 * PlayerModel().predict([1.0] + [0.0] * (len(FEATURES) - 1)) == pytest.approx(5.5)
    assert fit([]).weights == pytest.approx(PRIOR_MEAN)


def test_model_recovers_known_player_behaviour():
    rng = random.Random(0)
    truth = [-1.0, 3.0, 2.0, -1.0, 0.0, 0.5, 0.0, 0.0, 0.0]
    rows = []
    for _ in range(3000):
        own = rng.random() < 0.33
        x = [1.0, float(own), float(not own and rng.random() < 0.5), rng.choice([-1.0, 0.0, 1.0]),
             float(rng.random() < 0.5), rng.choice([-1, -0.5, 0, 0.5, 1]), rng.random(), 0.0, 0.0]
        rows.append((x, rng.random() < sigmoid(sum(a * b for a, b in zip(truth, x)))))
    assert fit(rows).weights[:4] == pytest.approx(truth[:4], abs=0.5)


def test_headline_share_moves_in_small_bounded_steps():
    assert next_headline_share(0.5, [3, 3, 4]) == 0.6
    assert next_headline_share(0.5, [7, 8, 7]) == 0.4
    assert next_headline_share(0.5, [5, 6, 5]) == 0.5
    assert next_headline_share(0.8, [0, 0, 0]) == 0.8


def test_lessons_roll_back_only_after_a_clear_failure():
    history = [{"feedback": {"loss": 0.5}, "previous_strategy": {"guidelines": ["good"]}}]
    assert should_roll_back(4.0, history, ["new"]) == ["good"]
    assert should_roll_back(1.0, history, ["new"]) is None
    assert should_roll_back(4.0, history, ["good"]) is None


def test_update_uses_play_results_and_saves(puzzle, workspace):
    plays = [Play(persona=name, gave_up=True, words_solved=0,
                  attempts=[Attempt(word=w.id, guess="") for w in puzzle.words[:limit]])
             for name, limit in (("sports_fan", 3), ("entertainment_fan", 4), ("current_affairs_fan", 6))]
    rows = observations(puzzle, plays)
    assert len(rows) == 24 and sum(r["tried"] for r in rows) == 13
    feedback = analyse(puzzle, plays, rows)
    assert feedback["personas"]["sports_fan"]["verdict"] == "too hard"
    assert feedback["personas"]["sports_fan"]["longest_miss_streak"] == 3
    assert len(feedback["difficult_clues"]) == 8
    llm = FakeLLM(lambda *a: {"analysis": "Too hard.", "guidelines": ["Use plainer hints"] * 9})
    new, analysis, changes = update_strategy(Strategy(), rows, rows, feedback, [], llm)
    assert new.version == 1 and new.headline_share == 0.6 and len(new.guidelines) == 5
    assert new.player_model.weights[0] < PRIOR_MEAN[0]  # nobody solved anything: expect less
    assert analysis and changes
    save_strategy(Strategy())
    save_strategy(new)
    assert load_strategy() == new
    assert rollback(0) == Strategy() == load_strategy()
