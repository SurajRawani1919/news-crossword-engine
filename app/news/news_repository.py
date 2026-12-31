"""The day's edition: collected once, then read from disk."""
from __future__ import annotations

from collections import Counter

from app.config import DATA_DIR, load_settings
from app.llm.llm_client import LLM
from app.models import Article, export_topic
from app.news.news_classifier import choose_edition
from app.news.news_fetcher import NewsError, NewsFetcher
from app.news.news_processor import extract_article, is_duplicate, limit_length
from app.news.news_validator import has_enough_content, validate_publication_date
from app.storage.json_repository import load_json, save_json
from app.utils.logger import get_logger

log = get_logger(__name__)


def fetch_news(news_date: str, llm: LLM, fetcher: NewsFetcher | None = None) -> list[Article]:
    """Return the verified edition for news_date, or raise NewsError."""
    path = DATA_DIR / "news" / f"{news_date}.json"
    if path.exists():
        return [Article.model_validate(a) for a in load_json(path)]
    cfg = load_settings()["news"]
    fetcher = fetcher or NewsFetcher()
    chosen = choose_edition(fetcher.list_links(news_date), llm)
    pages = fetcher.download([link for link, _ in chosen])

    articles: list[Article] = []
    counts: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    for link, category in chosen:
        data = extract_article(pages.get(link.url, ""))
        if data is None or not data["title"] or not has_enough_content(data["content"]):
            rejected["missing or short text"] += 1
        elif not validate_publication_date(data["published_at"], news_date):
            rejected["wrong publication date"] += 1
        elif is_duplicate(data["title"], [a.title for a in articles]):
            rejected["duplicate story"] += 1
        elif counts[category] < cfg["quotas"][category]:
            counts[category] += 1
            articles.append(Article(
                id=f"A{len(articles) + 1}", title=data["title"], url=link.url, category=category,
                content=limit_length(data["content"], cfg["max_article_chars"]),
                published_date=news_date, source=link.source,
            ))
    log.info("%s edition: %s; rejected %s", news_date, dict(counts), dict(rejected))

    topics = Counter(export_topic(a.category) for a in articles)
    short = [t for t in ("sports", "entertainment", "current_affairs") if topics[t] < cfg["min_per_topic"]]
    if short:
        raise NewsError(f"Too few verified {', '.join(short)} articles for {news_date}: {dict(topics)}")
    save_json(path, [a.model_dump() for a in articles])
    # A text-free index can be committed, so the day's sources stay auditable.
    save_json(DATA_DIR / "news_index" / f"{news_date}.json", [a.model_dump(exclude={"content"}) for a in articles])
    return articles
