import inspect
import json

import pytest

from app.player.answer_evaluator import AnswerEvaluator, make_player_view
from app.player.knowledge_filter import build_knowledge
from app.player.persona_manager import run_all_personas
from app.player.personas import load_personas
from app.player.player_agent import PlayerAgent
from app.validation.puzzle_validator import export_puzzle, official_errors
from tests.conftest import FakeLLM

PERSONAS = load_personas()


def scripted(puzzle, right):
    """A player who works through the words in order; right[i] says whether guess i is correct."""
    moves = iter([{"word": w.id, "guess": w.answer if ok else "WRONG"} for w, ok in zip(puzzle.words, right)])
    return FakeLLM(lambda *a: next(moves))


def play(puzzle, persona, right):
    agent = PlayerAgent(PERSONAS[persona], "news", scripted(puzzle, right))
    return agent.play(make_player_view(puzzle), AnswerEvaluator(puzzle).check)


def test_personas_match_the_assignment():
    assert {n: p.miss_limit for n, p in PERSONAS.items()} == {
        "sports_fan": 3, "entertainment_fan": 4, "current_affairs_fan": 6}
    assert PERSONAS["current_affairs_fan"].full_access == ("politics", "business", "tech")


@pytest.mark.parametrize("name,own", [("sports_fan", "wicket"), ("entertainment_fan", "trailer"),
                                      ("current_affairs_fan", "budget")])
def test_full_text_only_for_own_topics(articles, name, own):
    text = build_knowledge(articles, PERSONAS[name])
    for word in ("wicket", "trailer", "budget"):
        assert (f"The {word} was the talk" in text) is (word == own)
    assert all(a.title in text for a in articles)  # every headline is visible to everyone


@pytest.mark.parametrize("persona,limit", [("sports_fan", 3), ("entertainment_fan", 4), ("current_affairs_fan", 6)])
def test_gives_up_at_the_miss_limit(puzzle, persona, limit):
    result = play(puzzle, persona, [False] * 8)
    assert (len(result.attempts), result.gave_up, result.words_solved) == (limit, True, 0)


def test_a_correct_answer_resets_the_misses(puzzle):
    result = play(puzzle, "sports_fan", [False, False, True, False, False, True, False, False])
    assert (len(result.attempts), result.gave_up, result.words_solved) == (8, False, 2)


def test_blank_and_unknown_moves_are_misses(puzzle):
    moves = iter([{"word": puzzle.words[0].id, "guess": ""}, {"word": "99A", "guess": "ACTOR"},
                  {"word": puzzle.words[2].id}])
    agent = PlayerAgent(PERSONAS["sports_fan"], "news", FakeLLM(lambda *a: next(moves)))
    result = agent.play(make_player_view(puzzle), AnswerEvaluator(puzzle).check)
    assert result.gave_up and [a.guess for a in result.attempts] == ["", "", ""]


def test_player_never_receives_the_answers(puzzle, articles):
    dumped = json.dumps(make_player_view(puzzle).model_dump())
    for w in puzzle.words:
        assert w.answer not in dumped and w.candidate.source.url not in dumped
    # The agent's only inputs are a persona, its reading, an LLM, the view and a check function.
    assert list(inspect.signature(PlayerAgent.__init__).parameters) == ["self", "persona", "knowledge", "llm"]
    assert list(inspect.signature(PlayerAgent.play).parameters) == ["self", "view", "check"]
    llm = scripted(puzzle, [False] * 8)
    PlayerAgent(PERSONAS["current_affairs_fan"], "news", llm).play(
        make_player_view(puzzle), AnswerEvaluator(puzzle).check)
    for _, system, prompt, *_ in llm.prompts:
        assert not any(w.answer in system + prompt for w in puzzle.words)


def test_solved_letters_help_later_guesses(puzzle):
    llm = scripted(puzzle, [True] * 8)
    PlayerAgent(PERSONAS["sports_fan"], "news", llm).play(make_player_view(puzzle), AnswerEvaluator(puzzle).check)
    open_clues = [p[2].split("Your tries")[0] for p in llm.prompts]
    first = [line for line in open_clues[0].splitlines() if "[" in line]
    assert all(set(line.split("[")[1].split("]")[0]) <= {"_", " "} for line in first)
    assert any(c.isalpha() for line in open_clues[-1].splitlines() if "[" in line
               for c in line.split("[")[1].split("]")[0])


def test_all_personas_play_and_the_result_passes_the_checker(puzzle, articles):
    def handler(system, prompt, schema):
        word = prompt.split("filled in:\n")[1].split(" ")[0]
        answer = next(w.answer for w in puzzle.words if w.id == word)
        return {"word": word, "guess": answer if "sports fan" in system else ""}

    plays = run_all_personas(puzzle, articles, FakeLLM(handler))
    assert [p.words_solved for p in plays] == [8, 0, 0]
    assert official_errors(export_puzzle(puzzle, plays)) == []
