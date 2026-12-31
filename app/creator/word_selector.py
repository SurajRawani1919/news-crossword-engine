"""LLM proposes answers from the news; Python decides which are acceptable."""
from __future__ import annotations

import re
from collections import Counter

from pydantic import BaseModel

from app.config import load_settings
from app.llm.llm_client import LLM
from app.llm.prompt_templates import render
from app.models import Article, Candidate, Source
from app.player.answer_evaluator import normalise
from app.utils.logger import get_logger

log = get_logger(__name__)
CREATOR_SYSTEM = "You set the daily news crossword for a national newspaper in India. Reply with JSON only."


class RawItem(BaseModel):
    answer: str
    article_id: str
    evidence: str
    proper: bool = False


class RawItems(BaseModel):
    items: list[RawItem]


def words_in(text: str) -> set[str]:
    """Upper-case words of a text, also without a possessive ending."""
    tokens = re.findall(r"[^\W\d_]+(?:['\u2019.][^\W\d_]+)*", text)
    found = {normalise(t) for t in tokens}
    found |= {normalise(re.sub(r"['\u2019]s$", "", t)) for t in tokens}
    return found


def same_root(a: str, b: str) -> bool:
    """Rough test that two words are forms of one another (WIN/WINS, BOWL/BOWLER)."""
    a, b = sorted((a, b), key=len)
    if len(a) >= 3 and b.startswith(a) and len(b) - len(a) <= 3:
        return True
    prefix = 0
    while prefix < len(a) and a[prefix] == b[prefix]:
        prefix += 1
    return prefix >= max(5, len(a) - 1)


def reject_reason(item: RawItem, article: Article | None, kept: list[Candidate]) -> str | None:
    """Deterministic rules every answer must pass; None means accepted."""
    if article is None:
        return "unknown article"
    if not re.fullmatch(r"[A-Z]{3,9}", item.answer):
        return "not 3-9 letters A-Z"
    if item.answer not in words_in(f"{article.title} {article.content}"):
        return "answer not printed in article"
    if normalise(item.evidence) not in normalise(f"{article.title} {article.content}"):
        return "evidence not in article"
    if any(same_root(item.answer, c.answer) for c in kept):
        return "repeats another answer"
    return None


def select_words(articles: list[Article], headline_share: float, llm: LLM) -> list[Candidate]:
    """Extract and validate candidate answers."""
    cfg = load_settings()
    edition = "\n\n".join(f"[{a.id}] ({a.category}) {a.title}\n{a.content}" for a in articles)
    raw = llm.ask(
        CREATOR_SYSTEM,
        render("word_extraction", count=cfg["creator"]["candidates_requested"],
               headline_percent=round(headline_share * 100), edition=edition),
        RawItems, cfg["llm"]["creator_model"], cfg["llm"]["creator_effort"],
    )
    by_id = {a.id: a for a in articles}
    kept: list[Candidate] = []
    dropped: Counter[str] = Counter()
    for item in raw.items:
        item.answer = item.answer.strip().upper()
        article = by_id.get(item.article_id)
        reason = reject_reason(item, article, kept)
        if reason or article is None:
            dropped[reason or "unknown article"] += 1
            continue
        kept.append(Candidate(
            answer=item.answer, article_id=article.id, category=article.category, evidence=item.evidence,
            proper=item.proper, in_headline=item.answer in words_in(article.title),
            source=Source(title=article.title, url=article.url, published_date=article.published_date),
        ))
    log.info("answers: %d proposed, %d kept; dropped %s", len(raw.items), len(kept), dict(dropped))
    return kept
