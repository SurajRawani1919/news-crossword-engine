"""Turn an article page into clean text, and drop duplicate stories."""
from __future__ import annotations

import json
import re
from html import unescape

STOPWORDS = set("a an and are as at after amid be by for from has he her his how in into is it its of on or over "
                "she says that the their to up was were what when who why will with you your".split())


def extract_article(html: str) -> dict[str, str] | None:
    """Read headline, body and timestamp from the page's schema.org NewsArticle block."""
    for block in re.findall(r"<script[^>]*application/ld\+json[^>]*>(.*?)</script>", html, re.S | re.I):
        try:
            data = json.loads(block, strict=False)
        except json.JSONDecodeError:
            continue
        for item in data if isinstance(data, list) else [data]:
            if isinstance(item, dict) and "NewsArticle" in str(item.get("@type")) and item.get("articleBody"):
                return {
                    "title": best_title(drop_site_label(clean_text(item.get("headline") or "")), html),
                    "content": clean_text(item["articleBody"]),
                    "published_at": item.get("datePublished") or "",
                }
    return None


def best_title(headline: str, html: str) -> str:
    """Some pages lose apostrophes in the headline field; og:title has the same words intact."""
    match = re.search(r'<meta[^>]*property="og:title"[^>]*content="([^"]*)"', html)
    shown = drop_site_label(clean_text(match.group(1))) if match else ""
    same = re.sub(r"\W", "", shown) == re.sub(r"\W", "", headline)
    return shown if shown and same else headline


def drop_site_label(title: str) -> str:
    """'Kohli wins it | Cricket' -> 'Kohli wins it'."""
    return re.sub(r"\s+\|\s+[^|]{1,30}$", "", title)


def clean_text(text: str) -> str:
    """Unescape entities, strip tags and collapse whitespace."""
    text = re.sub(r"<[^>]+>", " ", unescape(unescape(text)))
    return re.sub(r"\s+", " ", text.replace("\ufffd", "'")).strip()


def limit_length(text: str, limit: int) -> str:
    """Trim very long articles at a sentence end. Creator and players share the same text."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    return cut[: cut.rfind(". ") + 1] or cut


def content_words(text: str) -> set[str]:
    """Meaningful lower-case words of a text."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 2}


def is_duplicate(title: str, others: list[str], threshold: float = 0.5) -> bool:
    """True when a headline mostly repeats one already kept (two outlets, one story)."""
    words = content_words(title)
    for other in others:
        kept = content_words(other)
        if words and kept and len(words & kept) / min(len(words), len(kept)) >= threshold:
            return True
    return False
