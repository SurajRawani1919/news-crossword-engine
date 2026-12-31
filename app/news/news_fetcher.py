"""Find and download one day's articles from publishers' own daily archives."""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html import unescape
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from app.config import load_settings
from app.utils.logger import get_logger
from app.utils.retry import with_retry

log = get_logger(__name__)


class NewsError(RuntimeError):
    """The requested day's news could not be collected. Never papered over with another day."""


@dataclass(frozen=True)
class Link:
    url: str
    section: str
    slug: str
    source: str


def parse_sitemap(xml: str, source: str) -> list[Link]:
    """Extract article links; the first path segment is the publisher's section."""
    links = {}
    for raw in re.findall(r"<loc>\s*(.*?)\s*</loc>", xml, re.S):
        url = unescape(raw)
        parts = [p for p in urlsplit(url).path.split("/") if p]
        if len(parts) >= 2:
            links[url] = Link(url, parts[0], parts[-1].replace("-", " "), source)
    return list(links.values())


class NewsFetcher:
    """HTTP access with robots.txt checks, bounded concurrency and retries."""

    def __init__(self, client: httpx.Client | None = None) -> None:
        self.cfg = load_settings()["news"]
        self.client = client or httpx.Client(
            headers={"User-Agent": self.cfg["user_agent"]}, timeout=30, follow_redirects=True
        )
        self._robots: dict[str, RobotFileParser] = {}

    def _get(self, url: str) -> str:
        def once() -> str:
            response = self.client.get(url)
            if response.status_code in (429, 500, 502, 503, 504):
                response.raise_for_status()
            if response.status_code != 200:
                raise NewsError(f"HTTP {response.status_code} for {url}")
            return response.text

        return with_retry(once, 4, (httpx.HTTPError,), what=f"GET {url[:90]}")

    def _allowed(self, host: str, url: str) -> bool:
        if host not in self._robots:
            parser = RobotFileParser()
            parser.parse(self._get(f"https://{host}/robots.txt").splitlines())
            self._robots[host] = parser
        return self._robots[host].can_fetch(self.cfg["user_agent"], url)

    def list_links(self, news_date: str) -> list[Link]:
        """Links in every source's sitemap for exactly news_date."""
        links: list[Link] = []
        for source in self.cfg["sources"]:
            url = f"https://{source['host']}" + self.cfg["sitemap_path"].format(date=news_date)
            try:
                if not self._allowed(source["host"], url):
                    log.warning("robots.txt disallows %s", url)
                    continue
                found = parse_sitemap(self._get(url), source["name"])
            except (httpx.HTTPError, NewsError) as error:
                log.warning("%s unavailable for %s: %s", source["name"], news_date, error)
                continue
            log.info("%s lists %d pages for %s", source["name"], len(found), news_date)
            links += found
        if not links:
            raise NewsError(f"No source has an archive for {news_date}")
        return links

    def download(self, links: list[Link]) -> dict[str, str]:
        """Fetch pages concurrently; failures are logged and left out."""
        def one(link: Link) -> tuple[str, str | None]:
            try:
                if self._allowed(urlsplit(link.url).netloc, link.url):
                    return link.url, self._get(link.url)
            except (httpx.HTTPError, NewsError) as error:
                log.warning("skipping article: %s", error)
            return link.url, None

        with ThreadPoolExecutor(self.cfg["max_concurrency"]) as pool:
            return {url: html for url, html in pool.map(one, links) if html}
