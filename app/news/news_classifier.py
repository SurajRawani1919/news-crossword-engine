"""Pick the day's edition: which stories run, and in which category."""
from __future__ import annotations

from pydantic import BaseModel

from app.config import load_settings
from app.llm.llm_client import LLM
from app.llm.prompt_templates import render
from app.models import Category
from app.news.news_fetcher import Link

# Sections whose category is certain. A None section needs a judgement from the headline.
# Local-city, opinion, gallery and press-release sections are left out altogether.
SECTIONS: dict[str, Category | None] = {
    "sports": "sports", "sport": "sports", "cricket": "sports", "entertainment": "entertainment", "business": "business",
    "tech": "tech", "technology": "tech", "india": None, "india-news": None, "world": None, "world-news": None,
    "lifestyle": None, "trending": None,
}


class Pick(BaseModel):
    n: int
    category: Category


class Edition(BaseModel):
    picks: list[Pick]


def choose_edition(links: list[Link], llm: LLM) -> list[tuple[Link, Category]]:
    """Ask the utility model to act as news editor over the headline list."""
    cfg = load_settings()
    usable = [link for link in links if link.section in SECTIONS]
    quotas = {k: round(v * 1.35) for k, v in cfg["news"]["quotas"].items()}  # spare for failed pages
    listing = "\n".join(f"{i}. [{link.section}] {link.slug}" for i, link in enumerate(usable))
    edition = llm.ask(
        "You are the front-page editor of an Indian national newspaper. Reply with JSON only.",
        render("news_editor", quotas=", ".join(f"{v} {k}" for k, v in quotas.items()), listing=listing),
        Edition, cfg["llm"]["utility_model"], cfg["llm"]["utility_effort"],
    )
    chosen, seen = [], set()
    for pick in edition.picks:
        if 0 <= pick.n < len(usable) and pick.n not in seen:
            seen.add(pick.n)
            link = usable[pick.n]
            chosen.append((link, SECTIONS[link.section] or pick.category))
    return chosen
