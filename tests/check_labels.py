"""Check the questions against the docs: python -m tests.check_labels

Every expected section must exist and contain the facts we expect in answers.
"""

import re
import sys

from app.chunker import chunk_page
from app.config import ROOT
from app.index import load_pages
from eval.run import load_questions


def main() -> int:
    sections: dict[str, str] = {}
    for page in load_pages():
        for chunk in chunk_page(page):
            sections[chunk["source_url"]] = sections.get(chunk["source_url"], "") + chunk["text"]
    problems = 0
    for file in ("dev.jsonl", "test.jsonl", "hard.jsonl", "exact_names.jsonl"):
        for item in load_questions(ROOT / "eval" / file):
            missing = [url for url in item["expected"] if url not in sections]
            text = " ".join(sections.get(url, "") for url in item["expected"])
            facts = [f for f in item["answer_has"] if not re.search(f, text, re.IGNORECASE)]
            if missing or facts:
                problems += 1
                print(f"{file}: {item['question']}\n   no section: {missing}  no fact: {facts}")
    print(f"{problems} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
