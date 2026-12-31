"""Shared fixtures. No test in this folder touches the network or a real LLM."""
from __future__ import annotations

import random

import pytest

import app.learning.learning_repository as learning_repository
import app.news.news_fetcher as news_fetcher
import app.news.news_repository as news_repository
import app.orchestration.pipeline as pipeline
import app.orchestration.round_manager as round_manager
import app.utils.retry as retry
from app.config import load_settings
from app.creator.candidate_ranker import Plan
from app.creator.creator_agent import assemble
from app.creator.crossword_builder import build_layout
from app.models import Article, Candidate, Source

DAY = "2026-12-20"
WORDS = {
    "sports": ["WICKET", "MEDAL", "SPINNER", "STRIKER", "GOAL", "CAPTAIN", "SERIES", "TROPHY"],
    "entertainment": ["TRAILER", "ALBUM", "ACTOR", "SINGER", "SEQUEL", "CONCERT", "MOVIE", "DRAMA"],
    "politics": ["BUDGET", "MERGER", "MARKET", "SENATE", "TREATY", "RUPEE", "TARIFF", "ELECTION"],
}


def make_articles(day: str = DAY) -> list[Article]:
    """One made-up article per word. Even-numbered words are also in the headline."""
    articles = []
    for category, words in WORDS.items():
        for i, word in enumerate(words):
            subject = word.title() if i % 2 == 0 else f"{category} item {i}"
            articles.append(Article(
                id=f"A{len(articles) + 1}", title=f"{subject} makes news", category=category, published_date=day,
                content=f"The {word.lower()} was the talk of the day.", url=f"https://example.com/{day}/{word.lower()}"))
    return articles


def make_candidates(articles: list[Article]) -> list[Candidate]:
    out = []
    for article in articles:
        answer = article.url.rsplit("/", 1)[1].upper()
        out.append(Candidate(
            answer=answer, article_id=article.id, category=article.category, evidence=article.content,
            in_headline=answer in article.title.upper(), clues={lv: f"Clue ({lv})" for lv in ("easy", "medium", "hard")},
            source=Source(title=article.title, url=article.url, published_date=article.published_date)))
    return out


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    """Fresh site gates without pauses, and instant retries."""
    news = load_settings()["news"]
    monkeypatch.setitem(news, "seconds_between_requests", 0)
    monkeypatch.setitem(news, "cooldown_seconds", 0)
    monkeypatch.setattr(news_fetcher, "GATES", {})
    monkeypatch.setattr(news_fetcher, "SITEMAPS", {})
    monkeypatch.setattr(retry.time, "sleep", lambda seconds: None)


@pytest.fixture
def articles():
    return make_articles()


@pytest.fixture
def candidates(articles):
    return make_candidates(articles)


@pytest.fixture
def puzzle(candidates):
    layout = build_layout([c.answer for c in candidates], random.Random(3))
    return assemble(Plan(layout, {p.answer: "medium" for p in layout}, 0.0), candidates, "test-1", DAY)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Point every module that writes files at a temporary folder."""
    for module in (learning_repository, news_repository, pipeline, round_manager):
        for name in ("DATA_DIR", "LOG_DIR", "CONFIG_DIR"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, tmp_path / name.split("_")[0].lower())
    return tmp_path


class FakeLLM:
    """Scripted stand-in: handler(system, prompt, schema) returns a dict for the schema."""

    def __init__(self, handler):
        self.handler, self.prompts = handler, []

    def ask(self, system, prompt, schema, model, effort):
        self.prompts.append((schema.__name__, system, prompt, model, effort))
        return schema.model_validate(self.handler(system, prompt, schema))
