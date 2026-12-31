"""Publication-date and content checks."""
from __future__ import annotations

from app.config import load_settings
from app.utils.date_utils import to_local_date


def validate_publication_date(published_at: str, expected_date: str) -> bool:
    """True only when the page's own timestamp falls on expected_date, Indian time."""
    try:
        return to_local_date(published_at, load_settings()["news"]["timezone"]) == expected_date
    except ValueError:
        return False


def has_enough_content(content: str) -> bool:
    return len(content) >= load_settings()["news"]["min_article_chars"]
