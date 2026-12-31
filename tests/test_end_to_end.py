"""Five rounds, evaluation and control with a simulated LLM. This proves the wiring, not real learning."""
import re
from datetime import date

import pytest

from app.models import Article
from app.orchestration import pipeline, round_manager
from app.player.answer_evaluator import normalise
from app.storage.json_repository import load_json
from app.utils.date_utils import final_dates, training_dates
from tests.conftest import WORDS, FakeLLM, make_articles

SUBMISSION = date(2027, 1, 1)


def simulated_llm():
    """Knows the made-up news. As a player it answers only when the clue's word is in its reading."""
    hints = {f"hint{i}": w for i, w in enumerate(w for ws in WORDS.values() for w in ws)}
    code = {w: h for h, w in hints.items()}

    def handler(system, prompt, schema):
        name = schema.__name__
        if name == "RawItems":
            return {"items": [{"answer": w, "article_id": f"A{i + 1}", "evidence": f"The {w.lower()} was the talk"}
                              for i, w in enumerate(code)]}
        answers = re.findall(r"^ANSWER ([A-Z]+)", prompt, re.M)
        if name == "ClueSets":
            return {"items": [{"answer": a, **{lv: f"{code[a]} {lv}" for lv in ("easy", "medium", "hard")}}
                              for a in answers]}
        if name == "Reviews":
            score = dict(grounding=5, clarity=5, unambiguous=5, relevance=5)
            return {"items": [{"answer": a, "familiarity": 3, "scores": dict.fromkeys(("easy", "medium", "hard"), score)}
                              for a in answers]}
        if name == "Guesses":
            assert "ANSWER" not in prompt.replace("Answer each", "")
            return {"items": [{"n": 0, "guess": "WICKET"}]}
        if name == "Reflection":
            return {"analysis": "Simulated.", "guidelines": ["Simulated lesson"]}
        reading = {normalise(w) for w in system.split("TODAY'S READING")[1].split()}
        lines = re.findall(r"^(\d+[AD]) .*?\] (hint\d+)", prompt, re.M)
        for word, hint in lines:
            if hints[hint] in reading:
                return {"word": word, "guess": hints[hint]}
        return {"word": lines[0][0], "guess": ""}

    return FakeLLM(handler)


@pytest.fixture
def world(workspace, monkeypatch):
    def fetch(news_date, llm) -> list[Article]:
        return make_articles(news_date)

    monkeypatch.setattr(pipeline, "fetch_news", fetch)
    monkeypatch.setattr(round_manager, "fetch_news", fetch)
    from app.config import load_settings
    monkeypatch.setitem(load_settings()["creator"], "search_iterations", 150)
    return workspace


def test_dates_never_overlap():
    train, final = training_dates(SUBMISSION, 5, 5), final_dates(SUBMISSION)
    assert len(set(train)) == 5 and final[-1] == "2026-12-31"
    assert not set(train) & set(final) and max(train) < min(final)


def test_full_run(world):
    llm = simulated_llm()
    with pytest.raises(pipeline.PipelineError):
        pipeline.run_evaluation(3, SUBMISSION, llm)  # not trained yet

    entries = pipeline.run_training(5, SUBMISSION, llm)
    assert [e["round"] for e in entries] == [1, 2, 3, 4, 5]
    assert len({e["news_date"] for e in entries}) == 5
    assert len({e["player_fingerprint"] for e in entries}) == 1
    for before, after in zip(entries, entries[1:]):
        assert before["updated_strategy"] == after["previous_strategy"]  # each round starts from the last update
        assert before["previous_strategy"] != before["updated_strategy"]
    assert pipeline.load_strategy().trained_rounds == 5

    calls = len(llm.prompts)
    assert pipeline.run_training(5, SUBMISSION, llm) == entries and len(llm.prompts) == calls  # resumes, no rework

    strategy_file = world / "config" / "creator_strategy.json"
    frozen = strategy_file.read_text(encoding="utf-8")
    assert set(pipeline.run_evaluation(3, SUBMISSION, llm)) == {"final-1", "final-2", "final-3"}
    assert set(pipeline.run_control(llm, puzzles=2, games=2)) == {"control", "final"}
    assert strategy_file.read_text(encoding="utf-8") == frozen  # evaluation never learns

    manifest = load_json(world / "data" / "final" / "manifest.json")
    assert manifest["final_dates"][-1] == "2026-12-31"
    results = pipeline.validate_files()
    assert len(results) == 8 and not any(results.values())


def test_training_resumes_after_a_crash(world):
    llm = simulated_llm()
    healthy, rounds = llm.handler, []

    def crash_in_round_three(system, prompt, schema):
        if schema.__name__ == "RawItems":
            rounds.append(1)
            if len(rounds) == 3:
                raise RuntimeError("power cut")
        return healthy(system, prompt, schema)

    llm.handler = crash_in_round_three
    with pytest.raises(RuntimeError):
        pipeline.run_training(5, SUBMISSION, llm)
    assert len(pipeline.load_log()) == 2
    llm.handler = healthy
    assert len(pipeline.run_training(5, SUBMISSION, llm)) == 5


def test_evaluation_refuses_training_dates(world):
    llm = simulated_llm()
    pipeline.run_training(5, SUBMISSION, llm)
    with pytest.raises(pipeline.PipelineError, match="unseen"):
        pipeline.run_evaluation(3, date(2026, 12, 24), llm)
