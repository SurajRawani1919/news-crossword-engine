import json

import httpx
import pytest

from app.news import news_repository
from app.news.news_fetcher import NewsError, NewsFetcher, parse_sitemap
from app.news.news_processor import clean_text, extract_article, is_duplicate, limit_length
from app.news.news_validator import validate_publication_date
from tests.conftest import FakeLLM


def page(title="Big win", body="x" * 600, when="2026-12-20T10:00:00+05:30"):
    data = {"@type": "NewsArticle", "headline": title, "articleBody": body, "datePublished": when}
    return f'<script type="application/ld+json">{json.dumps(data)}</script>'


def test_publication_date_uses_indian_time():
    assert validate_publication_date("2026-12-20T23:59:00+05:30", "2026-12-20")
    assert validate_publication_date("2026-12-19T19:00:00Z", "2026-12-20")  # 00:30 on the 20th in India
    assert not validate_publication_date("2026-12-20T19:00:00Z", "2026-12-20")
    assert not validate_publication_date("", "2026-12-20")


def test_extracts_and_cleans_article():
    found = extract_article(page(title="A &amp; B | Cricket", body="<p>Hello&nbsp;there</p>"))
    assert found == {"title": "A & B", "content": "Hello there", "published_at": "2026-12-20T10:00:00+05:30"}
    assert extract_article("<html>no data</html>") is None
    assert clean_text("a \n b") == "a b"


def test_title_keeps_apostrophes_only_when_the_words_match():
    og = '<meta property="og:title" content="Kohli&#x27;s gesture"/>'
    assert extract_article(og + page(title="Kohlis gesture"))["title"] == "Kohli's gesture"
    assert extract_article(og + page(title="Another story"))["title"] == "Another story"


def test_duplicate_headlines():
    kept = ["India beat Australia by six wickets in Perth Test"]
    assert is_duplicate("India beat Australia in Perth, win Test by six wickets", kept)
    assert not is_duplicate("Rupee falls to record low against dollar", kept)


def test_long_text_is_cut_at_a_sentence():
    assert limit_length("One two. Three four. Five", 22) == "One two. Three four."


def test_sitemap_links_have_sections_and_skip_other_days():
    xml = """<url><loc> https://x.in/sports/a-b-101798736079531.html </loc><lastmod>2026-12-20T01:00:00+05:30</lastmod></url>
             <url><loc>https://x.in/sports/late</loc><lastmod>2026-12-21T01:00:00+05:30</lastmod></url>
             <url><loc>https://x.in/tech/undated</loc></url><url><loc>https://x.in/</loc></url>"""
    assert [(k.section, k.slug) for k in parse_sitemap(xml, "X", "2026-12-20")] == [("sports", "a b"), ("tech", "undated")]


def fetcher_for(handler):
    return NewsFetcher(httpx.Client(transport=httpx.MockTransport(handler)))


def test_robots_txt_is_obeyed():
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /")
        raise AssertionError("fetched a disallowed page")

    with pytest.raises(NewsError):
        fetcher_for(handler).list_links("2026-12-20")


def test_missing_day_raises_instead_of_using_another_day():
    def handler(request):
        return httpx.Response(200 if request.url.path == "/robots.txt" else 404, text="")

    with pytest.raises(NewsError, match="2026-12-20"):
        fetcher_for(handler).list_links("2026-12-20")


def test_stops_asking_a_site_that_keeps_refusing():
    asked = []

    def handler(request):
        asked.append(request.url)
        return httpx.Response(429)

    fetcher = fetcher_for(handler)
    for _ in range(3):
        with pytest.raises(NewsError):
            fetcher._get("https://x.in/a")
    assert len(asked) == 3


def test_edition_drops_wrong_dates_and_duplicates(workspace):
    topics = {"sports": "sports", "entertainment": "entertainment", "business": "business"}
    subjects = "alpha bravo carol delta eagle fjord".split()
    urls = [f"https://www.hindustantimes.com/{t}/{s}" for t in topics for s in subjects]
    urls += ["https://www.hindustantimes.com/sports/old", "https://www.hindustantimes.com/sports/copy"]

    def handler(request):
        path = request.url.path
        if path == "/robots.txt":
            return httpx.Response(200, text="")
        if "sitemap" in path:
            if "newindianexpress" in request.url.host:
                return httpx.Response(404)
            return httpx.Response(200, text="".join(f"<url><loc>{u}</loc></url>" for u in urls))
        section, slug = path.strip("/").split("/")
        if slug == "old":
            return httpx.Response(200, text=page("Yesterday news", when="2026-12-19T10:00:00+05:30"))
        if slug == "copy":
            return httpx.Response(200, text=page("sportsalpha alphasports"))
        return httpx.Response(200, text=page(f"{section}{slug} {slug}{section}"))

    llm = FakeLLM(lambda *a: {"picks": [{"n": i, "category": "other"} for i in range(len(urls))]})
    result = news_repository.fetch_news("2026-12-20", llm, fetcher_for(handler))
    titles = [a.title for a in result]
    assert "Yesterday news" not in titles
    assert titles.count("sportsalpha alphasports") == 1
    assert {a.published_date for a in result} == {"2026-12-20"}
    # Certain sections keep their category whatever the model says.
    assert {a.category for a in result} == {"sports", "entertainment", "business"}
    index = (workspace / "data" / "news_index" / "2026-12-20.json").read_text(encoding="utf-8")
    assert '"content"' not in index
