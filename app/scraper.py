"""Download the listed pages politely, keeping raw HTML in a local cache."""

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpx

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
MAX_REDIRECTS = 5
MAX_WAIT_SECONDS = 60
RETRYABLE = {429, 500, 502, 503, 504}


class ScrapeError(Exception):
    """A page could not be fetched. Only `permanent` failures are remembered."""

    def __init__(self, message: str, permanent: bool = False):
        super().__init__(message)
        self.permanent = permanent


def normalize_url(url: str) -> str:
    """Make equivalent URLs equal: no fragment, lowercase host, trailing slash."""
    parts = urlsplit(url.strip())
    path = parts.path or "/"
    if not path.endswith("/") and "." not in path.rsplit("/", 1)[-1]:
        path += "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


def read_urls(path: Path) -> tuple[list[str], list[str]]:
    """Return (unique normalized URLs, original lines that were duplicates)."""
    unique: list[str] = []
    duplicates: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        url = normalize_url(line)
        if url in unique:
            duplicates.append(line)
        else:
            unique.append(url)
    return unique, duplicates


def slug_for(url: str) -> str:
    path = urlsplit(url).path.strip("/").replace("/", "__") or "index"
    return path.removeprefix("docs__")


@dataclass
class Report:
    downloaded: list[str] = field(default_factory=list)
    cached: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    redirects: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    requests_made: int = 0


class Scraper:
    def __init__(self, client: httpx.Client, data_dir: Path, user_agent: str, delay: float):
        self.client = client
        self.user_agent = user_agent
        self.delay = delay
        self.raw_dir = data_dir / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.raw_dir / "manifest.json"
        # "pages" is keyed by final URL; "aliases" maps redirecting URLs to it.
        self.manifest = {"pages": {}, "aliases": {}, "failed": {}}
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.robots: dict[str, RobotFileParser] = {}
        self.last_request = 0.0
        self.report = Report()

    def run(self, urls: list[str], refresh: bool = False) -> Report:
        for url in urls:
            try:
                self._process(url, refresh)
            except ScrapeError as exc:
                log.warning("Skipping %s: %s", url, exc)
                self.report.failed[url] = str(exc)
                if exc.permanent:
                    self.manifest["failed"][url] = str(exc)
                    final = self.manifest["aliases"].pop(url, url)
                    self.manifest["pages"].pop(final, None)
                    self._save_manifest()
        return self.report

    def _process(self, url: str, refresh: bool) -> None:
        final = self.manifest["aliases"].get(url, url)
        page = self.manifest["pages"].get(final)
        have_file = page is not None and (self.raw_dir / page["file"]).exists()
        if not refresh:
            if have_file:
                self.report.cached.append(final)
                if final != url:
                    self.report.redirects[url] = final
                return
            if url in self.manifest["failed"]:
                self.report.failed[url] = self.manifest["failed"][url] + " (remembered)"
                return

        response, final = self._fetch(url, page if have_file else None)
        self.manifest["failed"].pop(url, None)
        self.manifest["aliases"].pop(url, None)
        if final != url:
            self.manifest["aliases"][url] = final
            self.report.redirects[url] = final

        if response.status_code == 304:
            self.report.unchanged.append(final)
        else:
            file = slug_for(final) + ".html"
            (self.raw_dir / file).write_bytes(response.content)
            self.manifest["pages"][final] = {
                "file": file,
                "etag": response.headers.get("etag"),
                "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "sha256": hashlib.sha256(response.content).hexdigest(),
            }
            self.report.downloaded.append(final)
        self._save_manifest()

    def _fetch(self, url: str, cached: dict | None) -> tuple[httpx.Response, str]:
        """GET a page, following same-site redirects and checking robots at each hop."""
        host = urlsplit(url).netloc
        headers = {}
        if cached and cached.get("etag"):
            headers["If-None-Match"] = cached["etag"]
        for _ in range(MAX_REDIRECTS + 1):
            self._check_robots(url)
            response = self._get(url, headers)
            if response.has_redirect_location:
                url = normalize_url(urljoin(url, response.headers["location"]))
                if urlsplit(url).netloc != host:
                    raise ScrapeError(f"redirects to another site: {url}", permanent=True)
                continue
            if response.status_code == 304 and headers:
                return response, url
            if response.status_code != 200:
                raise ScrapeError(
                    f"HTTP {response.status_code}", permanent=response.status_code in (404, 410)
                )
            if "text/html" not in response.headers.get("content-type", ""):
                raise ScrapeError("not an HTML page", permanent=True)
            return response, url
        raise ScrapeError("too many redirects", permanent=True)

    def _get(self, url: str, headers: dict | None = None) -> httpx.Response:
        error = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            wait = self.last_request + self.delay - time.monotonic()
            if self.last_request and wait > 0:
                time.sleep(wait)
            pause = float(2**attempt)
            try:
                self.report.requests_made += 1
                response = self.client.get(url, headers=headers or {}, follow_redirects=False)
                if response.status_code not in RETRYABLE:
                    return response
                error = f"HTTP {response.status_code}"
                retry_after = response.headers.get("retry-after", "")
                if retry_after.isdigit():
                    pause = min(float(retry_after), MAX_WAIT_SECONDS)
            except httpx.TransportError as exc:
                error = f"{type(exc).__name__}: {exc}"
            finally:
                self.last_request = time.monotonic()
            if attempt < MAX_ATTEMPTS:
                time.sleep(pause)
        raise ScrapeError(f"gave up after {MAX_ATTEMPTS} attempts ({error})")

    def _check_robots(self, url: str) -> None:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self.robots:
            response = self._get(f"{origin}/robots.txt")
            parser = RobotFileParser()
            if response.status_code == 200:
                parser.parse(response.text.splitlines())
            elif 400 <= response.status_code < 500 and response.status_code not in (401, 403):
                parser.parse([])  # No robots.txt means no restrictions.
            else:
                raise ScrapeError(f"could not read robots.txt (HTTP {response.status_code})")
            self.delay = max(self.delay, float(parser.crawl_delay(self.user_agent) or 0))
            self.robots[origin] = parser
        if not self.robots[origin].can_fetch(self.user_agent, url):
            raise ScrapeError("disallowed by robots.txt")

    def _save_manifest(self) -> None:
        temp = self.manifest_path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")
        temp.replace(self.manifest_path)
