"""Measure quality: python -m eval.run [questions file] [--resume]

Input is JSON Lines (or a JSON list), one question per item:
  {"question": "...", "in_scope": true, "expected": ["https://...#section"], "answer_has": ["25%"]}
Only "question" and "in_scope" are required. "expected" lists acceptable sources, with or without
a section. "answer_has" lists patterns that a correct answer contains.

Search is measured directly. Answers go through the running API, as a user's would.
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
from app.gemini import ModelError, embed_queries
from app.scraper import normalize_url
from app.store import Store, StoreError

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
    """Does a search hit come from the expected page (or exact section)?"""
    if normalize_url(expected) not in [hit["url"], *hit["aliases"]]:
        return False
    if not section:
        return True
    return expected.partition("#")[2] == hit["source_url"].partition("#")[2]


def rank_of(hits: list[dict], expected: list[str], section: bool) -> int | None:
    for rank, hit in enumerate(hits, 1):
        if any(matches(hit, url, section) for url in expected):
            return rank
    return None


def question_vectors(questions: list[str]) -> list[list[float]]:
    """Embed questions, keeping the results on disk to save the daily quota."""
    file = settings.data_dir / "question_vectors.json"
    saved = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    prefix = f"{settings.embedding_model}/{settings.embedding_dimensions}/"
    new = [q for q in dict.fromkeys(questions) if prefix + q not in saved]
    if new:
        vectors = embed_queries(new, attempts=6, max_wait=65)
        saved.update({prefix + q: vector for q, vector in zip(new, vectors, strict=True)})
        file.parent.mkdir(exist_ok=True)
        file.write_text(json.dumps(saved), encoding="utf-8")
    return [saved[prefix + q] for q in questions]


def measure_search(questions: list[dict]) -> dict[str, list[int | None]]:
    """Rank of the first hit from an expected page, and from an expected section."""
    vectors = question_vectors([q["question"] for q in questions])
    store = Store()
    ranks: dict[str, list[int | None]] = {"page": [], "section": []}
    for question, vector in zip(questions, vectors, strict=True):
        hits = store.search(vector, max(DEPTHS))
        for level, found in ranks.items():
            found.append(rank_of(hits, question["expected"], section=level == "section"))
    return ranks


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
    pages = {normalize_url(source["url"]) for source in reply["sources"]}
    if question["expected"] and not pages & set(question["pages"]):
        return "cites a different page"
    return None


def percent(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "n/a"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("file", nargs="?", type=Path, default=ROOT / "eval" / "dev.jsonl")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--resume", action="store_true", help="reuse answers from the last run")
    parser.add_argument("--search-only", action="store_true", help="skip the answers")
    args = parser.parse_args()

    questions = load_questions(args.file)
    findable = [q for q in questions if q["in_scope"] and q["expected"]]
    failures = []

    try:
        search = measure_search(findable) if findable else {}
        aliases = {
            alias: chunk["url"] for chunk in Store().payloads().values() for alias in chunk["aliases"]
        }
    except (StoreError, ModelError) as exc:
        print(f"Cannot measure search: {exc}", file=sys.stderr)
        return 1
    print(f"{args.file.name}: {len(questions)} questions\n\nSEARCH ({len(findable)} questions)")
    for level, found in search.items():
        hits = "  ".join(
            f"top {k}: {percent(sum(r is not None and r <= k for r in found), len(found))}"
            for k in DEPTHS
        )
        mrr = sum(1 / r for r in found if r) / len(found)
        print(f"  right {level:8} {hits}  MRR {mrr:.2f}")
    for index, question in enumerate(findable):
        if search["section"][index] is None:
            page = search["page"][index]
            where = f"right page at rank {page}" if page else "right page not found either"
            failures.append((question["question"], f"search missed the section ({where})"))
    if args.search_only:
        show(failures)
        return 0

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
        pages = [normalize_url(url) for url in question["expected"]]
        question["pages"] = [aliases.get(page, page) for page in pages]
        problem = grade(question, replies[question["question"]])
        records.append(
            {
                "question": question["question"],
                "in_scope": question["in_scope"],
                "problem": problem,
                "reply": replies[question["question"]],
            }
        )
        if problem:
            failures.append((question["question"], problem))
    saved.parent.mkdir(exist_ok=True)
    saved.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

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
