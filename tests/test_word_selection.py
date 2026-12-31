import pytest

from app.creator.clue_generator import Review, Scores, apply_reviews, gives_away
from app.creator.test_solver import rate_access
from app.creator.word_selector import RawItem, reject_reason, same_root, select_words, words_in
from app.player.answer_evaluator import normalise
from tests.conftest import FakeLLM


def test_normalise():
    assert normalise(" Beyoncé's\tU.S. tour-1") == "BEYONCESUSTOUR"


def test_words_in_handles_possessives_and_abbreviations():
    assert {"KOHLI", "US", "RUPEE"} <= words_in("Kohli’s U.S. trip cost a rupee.")


@pytest.mark.parametrize("a,b,expected", [
    ("WIN", "WINS", True), ("BOWLER", "BOWLERS", True), ("DIRECT", "DIRECTOR", True),
    ("ACTOR", "ACTRESS", False), ("MARKET", "MARVEL", False), ("CAR", "CARNIVAL", False),
])
def test_same_root(a, b, expected):
    assert same_root(a, b) is expected


@pytest.mark.parametrize("answer,evidence,reason", [
    ("WICKET", "The wicket was the talk", None),
    ("WICKET", "The wicket fell twice", "evidence not in article"),
    ("BATSMAN", "The wicket was the talk", "answer not printed in article"),
    ("AB", "The wicket", "not 3-9 letters A-Z"),
    ("EXTRAORDINARY", "The wicket", "not 3-9 letters A-Z"),
])
def test_deterministic_answer_rules(articles, answer, evidence, reason):
    assert reject_reason(RawItem(answer=answer, article_id="A1", evidence=evidence), articles[0], []) == reason


def test_select_words_keeps_only_grounded_unique_answers(articles):
    items = [{"answer": a, "article_id": "A1", "evidence": "The wicket was the talk of the day."}
             for a in ("wicket", "WICKET", "INVENTED")] + [{"answer": "MEDAL", "article_id": "A99", "evidence": "x"}]
    found = select_words(articles, 0.5, FakeLLM(lambda *a: {"items": items}))
    assert [c.answer for c in found] == ["WICKET"]
    assert found[0].source.url == articles[0].url and found[0].in_headline


def test_clue_may_not_give_away_the_answer():
    assert gives_away("A new act or play", "ACTOR")  # check_puzzle.py ignores spaces
    assert gives_away("He bowls and bowled again", "BOWLER")
    assert not gives_away("Performer making a debut", "ACTOR")


def test_ungrounded_clues_are_dropped(candidates):
    good = Scores(grounding=5, clarity=5, unambiguous=4, relevance=5)
    bad = Scores(grounding=2, clarity=5, unambiguous=5, relevance=5)
    first, second = candidates[:2]
    kept = apply_reviews([first, second], {
        first.answer: Review(answer=first.answer, familiarity=9, scores={"easy": good, "medium": bad, "hard": good}),
        second.answer: Review(answer=second.answer, familiarity=3, scores={"easy": bad, "medium": bad, "hard": bad}),
    })
    assert [c.answer for c in kept] == [first.answer]
    assert set(kept[0].clues) == {"easy", "hard"} and kept[0].familiarity == 5


def test_blind_test_solver_never_sees_answers_or_stories(candidates, articles):
    first = candidates[0].answer
    llm = FakeLLM(lambda s, prompt, schema: {"items": [{"n": 0, "guess": first.lower()}, {"n": 1, "guess": "NOPE"}]})
    plain = [a.model_copy(update={"title": "Some headline"}) for a in articles]
    rate_access(candidates, plain, llm)
    assert candidates[0].access == {"easy": 1.0, "medium": 1.0, "hard": 1.0}
    assert set(candidates[1].access.values()) == {0.0}
    for _, _, prompt, *_ in llm.prompts:
        assert not any(c.answer in prompt.upper() for c in candidates)
