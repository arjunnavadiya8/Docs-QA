import httpx
import pytest

from app import scraper as module
from app.scraper import Scraper, normalize_url, read_urls

HTML = {"content-type": "text/html"}
SITE = "https://site.test"


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    waits = []
    monkeypatch.setattr(module.time, "sleep", waits.append)
    return waits


def make(tmp_path, routes, calls, robots="User-agent: *\nDisallow: /private/\n"):
    def handler(request):
        calls.append(request.url.path)
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text=robots)
        reply = routes[request.url.path]
        return reply(request) if callable(reply) else reply

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return Scraper(client, tmp_path, "test-bot", 1.5)


def test_normalize_and_duplicates(tmp_path):
    assert normalize_url("https://Site.test/a#frag") == "https://site.test/a/"
    file = tmp_path / "urls.txt"
    file.write_text(f"{SITE}/a/\n\n{SITE}/a#frag\n{SITE}/b/\n")
    assert read_urls(file) == ([f"{SITE}/a/", f"{SITE}/b/"], [f"{SITE}/a#frag"])


def test_second_run_makes_no_requests(tmp_path):
    calls = []
    routes = {
        "/a/": httpx.Response(200, headers=HTML, text="hi"),
        "/gone/": httpx.Response(404),
    }
    urls = [f"{SITE}/a/", f"{SITE}/gone/"]
    first = make(tmp_path, routes, calls).run(urls)
    assert first.downloaded == [urls[0]] and urls[1] in first.failed
    calls.clear()
    second = make(tmp_path, routes, calls).run(urls)
    assert calls == [] and second.cached == [urls[0]] and urls[1] in second.failed


def test_redirect_is_stored_under_final_url(tmp_path):
    routes = {
        "/old/": httpx.Response(301, headers={"location": "/new/"}),
        "/new/": httpx.Response(200, headers=HTML, text="hi"),
    }
    scraper = make(tmp_path, routes, [])
    report = scraper.run([f"{SITE}/old/"])
    assert report.redirects == {f"{SITE}/old/": f"{SITE}/new/"}
    assert list(scraper.manifest["pages"]) == [f"{SITE}/new/"]


def test_robots_rules_apply_to_redirect_targets(tmp_path):
    calls = []
    routes = {"/a/": httpx.Response(302, headers={"location": "/private/x/"})}
    report = make(tmp_path, routes, calls).run([f"{SITE}/a/", f"{SITE}/private/y/"])
    assert len(report.failed) == 2
    assert calls == ["/robots.txt", "/a/"]


def test_temporary_errors_are_retried_and_not_remembered(tmp_path):
    calls = []
    report = make(tmp_path, {"/a/": httpx.Response(503)}, calls).run([f"{SITE}/a/"])
    assert calls.count("/a/") == module.MAX_ATTEMPTS and report.failed
    routes = {"/a/": httpx.Response(200, headers=HTML, text="hi")}
    assert make(tmp_path, routes, []).run([f"{SITE}/a/"]).downloaded


def test_requests_are_spaced_out(tmp_path, no_sleep):
    routes = {p: httpx.Response(200, headers=HTML, text="hi") for p in ("/a/", "/b/")}
    make(tmp_path, routes, []).run([f"{SITE}/a/", f"{SITE}/b/"])
    assert len(no_sleep) == 2 and all(1 < wait <= 1.5 for wait in no_sleep)


def test_refresh_uses_etag(tmp_path):
    def reply(request):
        if request.headers.get("if-none-match") == '"v1"':
            return httpx.Response(304)
        return httpx.Response(200, headers=HTML | {"etag": '"v1"'}, text="hi")

    make(tmp_path, {"/a/": reply}, []).run([f"{SITE}/a/"])
    report = make(tmp_path, {"/a/": reply}, []).run([f"{SITE}/a/"], refresh=True)
    assert report.unchanged == [f"{SITE}/a/"] and not report.downloaded


def test_page_that_disappears_is_forgotten(tmp_path):
    url = f"{SITE}/a/"
    make(tmp_path, {"/a/": httpx.Response(200, headers=HTML, text="hi")}, []).run([url])
    scraper = make(tmp_path, {"/a/": httpx.Response(404)}, [])
    scraper.run([url], refresh=True)
    assert scraper.manifest["pages"] == {} and url in scraper.manifest["failed"]


def test_temporary_failure_on_refresh_keeps_the_page(tmp_path):
    url = f"{SITE}/a/"
    make(tmp_path, {"/a/": httpx.Response(200, headers=HTML, text="hi")}, []).run([url])
    scraper = make(tmp_path, {"/a/": httpx.Response(503)}, [])
    scraper.run([url], refresh=True)
    assert url in scraper.manifest["pages"]
