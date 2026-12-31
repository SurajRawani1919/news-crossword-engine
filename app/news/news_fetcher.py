"""Find and download one day's articles from publishers' own daily archives."""
from __future__ import annotations

import re
import threading
import time
from calendar import month_name
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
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


class SiteBusy(NewsError):
    """The site asked us to slow down (HTTP 429)."""


class HostGate:
    """One request at a time per site, with a pause between them, shared by the whole process.

    A site that answers 429 gets a cool-down. After MAX_REFUSALS in a row we stop asking it.
    """

    MAX_REFUSALS = 3

    def __init__(self, interval: float, cooldown: float) -> None:
        self.interval, self.cooldown = interval, cooldown
        self.lock = threading.Lock()
        self.ready_at = 0.0
        self.refusals = 0

    def fetch(self, client: httpx.Client, url: str) -> httpx.Response:
        with self.lock:
            if self.refusals >= self.MAX_REFUSALS:
                raise NewsError(f"site keeps refusing requests, not asking again: {url}")
            time.sleep(max(0.0, self.ready_at - time.monotonic()))
            try:
                response = client.get(url)
            finally:
                self.ready_at = time.monotonic() + self.interval
            if response.status_code == 429:
                self.refusals += 1
                wait = response.headers.get("retry-after", "")
                self.ready_at = time.monotonic() + (float(wait) if wait.isdigit() else self.cooldown)
                raise SiteBusy(f"HTTP 429 for {url}")
            self.refusals = 0
            return response


GATES: dict[str, HostGate] = {}
GATES_LOCK = threading.Lock()
SITEMAPS: dict[str, str] = {}


@dataclass(frozen=True)
class Link:
    url: str
    section: str
    slug: str
    source: str


def parse_sitemap(xml: str, source: str, news_date: str) -> list[Link]:
    """Article links for one day; the first path segment is the publisher's section.

    Monthly archives date each entry, so entries last changed on another day are skipped here.
    The article's own publication date is still checked after download.
    """
    links = {}
    for block in re.findall(r"<url>(.*?)</url>", xml, re.S):
        loc = re.search(r"<loc>\s*(.*?)\s*</loc>", block, re.S)
        changed = re.search(r"<lastmod>\s*(\d{4}-\d\d-\d\d)", block)
        if not loc or (changed and changed.group(1) != news_date):
            continue
        url = unescape(loc.group(1))
        parts = [p for p in urlsplit(url).path.split("/") if p]
        if len(parts) >= 2:
            slug = re.sub(r"(-\d{6,})?(\.html)?$", "", parts[-1])
            links[url] = Link(url, parts[0], slug.replace("-", " "), source)
    return list(links.values())


class NewsFetcher:
    """HTTP access with robots.txt checks, per-site pacing and retries."""

    def __init__(self, client: httpx.Client | None = None) -> None:
        self.cfg = load_settings()["news"]
        self.client = client or httpx.Client(
            headers={"User-Agent": self.cfg["user_agent"]}, timeout=30, follow_redirects=True
        )
        self._robots: dict[str, RobotFileParser] = {}

    def _get(self, url: str) -> str:
        host = urlsplit(url).netloc
        with GATES_LOCK:
            gate = GATES.setdefault(host, HostGate(self.cfg["seconds_between_requests"], self.cfg["cooldown_seconds"]))

        def once() -> str:
            response = gate.fetch(self.client, url)
            if response.status_code in (500, 502, 503, 504):
                response.raise_for_status()
            if response.status_code != 200:
                raise NewsError(f"HTTP {response.status_code} for {url}")
            return response.text

        return with_retry(once, 3, (httpx.HTTPError, SiteBusy), what=f"GET {url[:90]}")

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
            day = date.fromisoformat(news_date)
            url = f"https://{source['host']}" + source["archive"].format(
                date=news_date, year=day.year, month=month_name[day.month].lower())
            try:
                if not self._allowed(source["host"], url):
                    log.warning("robots.txt disallows %s", url)
                    continue
                if url not in SITEMAPS:  # a monthly archive serves several days
                    SITEMAPS[url] = self._get(url)
                found = parse_sitemap(SITEMAPS[url], source["name"], news_date)
            except (httpx.HTTPError, NewsError) as error:
                log.warning("%s unavailable for %s: %s", source["name"], news_date, error)
                continue
            log.info("%s lists %d pages for %s", source["name"], len(found), news_date)
            links += found
        if not links:
            raise NewsError(f"No source has an archive for {news_date}")
        return links

    def download(self, links: list[Link]) -> dict[str, str]:
        """Fetch pages, different sites in parallel; failures are logged and left out."""
        def one(link: Link) -> tuple[str, str | None]:
            try:
                if self._allowed(urlsplit(link.url).netloc, link.url):
                    return link.url, self._get(link.url)
            except (httpx.HTTPError, NewsError) as error:
                log.warning("skipping article: %s", error)
            return link.url, None

        with ThreadPoolExecutor(len(self.cfg["sources"]) * 2) as pool:
            return {url: html for url, html in pool.map(one, links) if html}
