"""Measure quality: python -m eval.run [questions file] [--resume]

Input is JSON Lines (or a JSON list), one question per item:
  {"question": "...", "in_scope": true, "expected": ["https://...#section"], "answer_has": ["25%"]}
Only "question" and "in_scope" are required. "expected" lists acceptable sources, with or without
a section. "answer_has" lists patterns that a correct answer contains.

Everything goes through the running API, which also returns the text it retrieved.
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import httpx

from app.config import ROOT, settings
from app.scraper import normalize_url

DEPTHS = (1, 3, settings.context_chunks)
WORKERS = 3
ATTEMPTS = 4
SECONDS_BETWEEN_QUESTIONS = 4  # Stays under the free tier's requests per minute.


def load_questions(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        items = json.loads(text)
    else:
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    questions = []
    for item in items:
        expected = item.get("expected", item.get("expected_url")) or []
        questions.append(
            {
                "question": item["question"],
                "in_scope": item["in_scope"],
                "expected": [expected] if isinstance(expected, str) else expected,
                "answer_has": item.get("answer_has", []),
            }
        )
    return questions


def matches(hit: dict, expected: str, section: bool) -> bool:
    """Does a retrieved chunk come from the expected page (or exact section)?"""
    page, _, anchor = hit["url"].partition("#")
    if normalize_url(expected) not in [page, *hit["aliases"]]:
        return False
    return not section or anchor == expected.partition("#")[2]


def rank_of(hits: list[dict], expected: list[str], section: bool) -> int | None:
    for rank, hit in enumerate(hits, 1):
        if any(matches(hit, url, section) for url in expected):
            return rank
    return None


def ask(api: str, question: str) -> dict:
    """Ask the API, waiting when it reports that the model is busy."""
    body = {"question": question, "include_context": True}
    for attempt in range(1, ATTEMPTS + 1):
        started = time.monotonic()
        try:
            response = httpx.post(f"{api}/ask", json=body, timeout=120)
            reply = response.json()
            if response.status_code == 200:
                return reply | {"seconds": round(time.monotonic() - started, 1)}
            code = reply["error"]["code"]
        except httpx.TransportError as exc:
            raise SystemExit(f"Cannot reach the API at {api}: {type(exc).__name__}") from exc
        except (ValueError, KeyError, TypeError):
            code = "unreadable_reply"
        if attempt < ATTEMPTS and code.startswith("llm"):
            time.sleep(10 * attempt)
        else:
            break
    return {"error": code}


def grade(question: dict, reply: dict) -> str | None:
    """Return what went wrong, or None if the reply is right."""
    if "error" in reply:
        return f"error: {reply['error']}"
    if not question["in_scope"]:
        return None if reply["refused"] else "answered an uncovered question"
    if reply["refused"]:
        return "wrongly refused"
    missing = [
        fact
        for fact in question["answer_has"]
        if not re.search(fact, reply["answer"], re.IGNORECASE)
    ]
    if missing:
        return f"answer lacks: {missing}"
    cited = {source["url"] for source in reply["sources"]}
    hits = [hit for hit in reply["context"] if hit["url"] in cited]
    if question["expected"] and not rank_of(hits, question["expected"], section=False):
        return "cites a different page"
    return None


def percent(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "n/a"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("file", nargs="?", type=Path, default=ROOT / "eval" / "dev.jsonl")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--resume", action="store_true", help="reuse answers from the last run")
    args = parser.parse_args()

    questions = load_questions(args.file)
    failures = []
    saved = ROOT / "eval" / "results" / f"{args.file.stem}.json"
    replies = {}
    if args.resume and saved.exists():
        old = json.loads(saved.read_text(encoding="utf-8"))
        replies = {r["question"]: r["reply"] for r in old if "error" not in r["reply"]}
    todo = [q["question"] for q in questions if q["question"] not in replies]
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = {}
        for question in todo:
            jobs[question] = pool.submit(ask, args.api, question)
            time.sleep(SECONDS_BETWEEN_QUESTIONS)
        replies.update({question: job.result() for question, job in jobs.items()})

    records = []
    for question in questions:
        reply = replies[question["question"]]
        problem = grade(question, reply)
        records.append(question | {"problem": problem, "reply": reply})
        if problem:
            failures.append((question["question"], problem))
    saved.parent.mkdir(exist_ok=True)
    saved.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{args.file.name}: {len(questions)} questions")
    findable = [r for r in records if r["in_scope"] and r["expected"] and "error" not in r["reply"]]
    print(f"\nSEARCH ({len(findable)} questions)")
    for level in ("page", "section"):
        ranks = [rank_of(r["reply"]["context"], r["expected"], level == "section") for r in findable]
        counts = [sum(r is not None and r <= k for r in ranks) for k in DEPTHS]
        tops = "  ".join(f"top {k}: {percent(n, len(ranks))}" for k, n in zip(DEPTHS, counts))
        print(f"  right {level:8} {tops}")
        if level == "section":
            missed = [r["question"] for r, rank in zip(findable, ranks) if rank is None]
            failures += [(question, "search missed the section") for question in missed]

    covered = [r for r in records if r["in_scope"]]
    uncovered = [r for r in records if not r["in_scope"]]
    refused = [r for r in covered if r["problem"] == "wrongly refused"]
    print("\nANSWERS")
    print(f"  Uncovered questions refused:  {percent(*count_right(uncovered))}")
    print(f"  Covered questions right:      {percent(*count_right(covered))}")
    print(f"  Covered but wrongly refused:  {percent(len(refused), len(covered))}")
    print(f"  Errors:                       {sum('error' in r['reply'] for r in records)}")
    used = Counter(
        r["reply"]["model"] or "none needed" for r in records if "error" not in r["reply"]
    )
    print(f"  Decided by:                   {dict(used)}")
    times = sorted(r["reply"]["seconds"] for r in records if "seconds" in r["reply"])
    if times:
        print(f"  Time per question:            median {median(times):.1f}s, slowest {times[-1]}s")
    show(failures)
    print(f"\nFull answers: {saved.relative_to(ROOT)}")
    return 0


def count_right(records: list[dict]) -> tuple[int, int]:
    return sum(r["problem"] is None for r in records), len(records)


def show(failures: list[tuple[str, str]]) -> None:
    print(f"\nFAILURES ({len(failures)})")
    for question, problem in failures:
        print(f"  - {question}\n      {problem}")


if __name__ == "__main__":
    sys.exit(main())
