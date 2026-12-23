"""Command line: python -m app.scrape [--refresh]"""

import argparse
import json
import logging
import sys

import httpx

from app.cleaner import CleanError, clean_page
from app.config import settings
from app.scraper import Scraper, read_urls, slug_for


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and clean the pages in urls.txt")
    parser.add_argument("--refresh", action="store_true", help="check cached pages for changes")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    urls, duplicates = read_urls(settings.urls_file)
    with httpx.Client(headers={"User-Agent": settings.user_agent}, timeout=30) as client:
        scraper = Scraper(
            client, settings.data_dir, settings.user_agent, settings.request_delay_seconds
        )
        report = scraper.run(urls, refresh=args.refresh)
    report.duplicates = duplicates

    aliases: dict[str, list[str]] = {}
    for source, final in scraper.manifest["aliases"].items():
        aliases.setdefault(final, []).append(source)

    pages_dir = settings.data_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    finals = dict.fromkeys(report.downloaded + report.unchanged + report.cached)
    counts: dict[str, int] = {}
    for url in finals:
        raw = scraper.raw_dir / scraper.manifest["pages"][url]["file"]
        try:
            page = clean_page(raw.read_bytes(), url)
        except CleanError as exc:
            report.failed[url] = f"cleaning failed: {exc}"
            continue
        page["aliases"] = aliases.get(url, [])
        path = pages_dir / f"{slug_for(url)}.json"
        path.write_text(json.dumps(page, indent=2, ensure_ascii=False), encoding="utf-8")
        counts[url] = len(page["blocks"])

    # Drop pages that left urls.txt or no longer exist. Pages that only failed
    # temporarily keep their last good copy.
    known = scraper.manifest["pages"]
    keep = {scraper.manifest["aliases"].get(url, url) for url in urls} & known.keys()
    for path in pages_dir.glob("*.json"):
        if path.stem not in {slug_for(url) for url in keep}:
            path.unlink()
            print(f"Removed outdated page: {path.stem}")

    print(f"Requests made: {report.requests_made} (including robots.txt)")
    print(
        f"Downloaded: {len(report.downloaded)}  Unchanged: {len(report.unchanged)}  "
        f"From cache: {len(report.cached)}"
    )
    print(f"Duplicates skipped: {len(duplicates)}")
    for url in duplicates:
        print(f"  {url}")
    print(f"Redirects: {len(report.redirects)}")
    for source, final in report.redirects.items():
        print(f"  {source} -> {final}")
    print(f"Failed: {len(report.failed)}")
    for url, reason in report.failed.items():
        print(f"  {url}: {reason}")
    print(f"Clean pages written: {len(counts)}")
    for url, count in counts.items():
        print(f"  {count:4} blocks  {url}")
    return 0 if counts else 1


if __name__ == "__main__":
    sys.exit(main())
