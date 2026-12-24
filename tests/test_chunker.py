import json

import pytest

from app.chunker import MAX_CHARS, chunk_page
from app.config import settings


def make_page(*blocks):
    return {
        "url": "https://x.test/a/", "title": "A", 
        "blocks": [{"heading_path": ["H"], "anchor": "h"} | b for b in blocks],
    }  # fmt: skip


def text(value, **extra):
    return {"type": "text", "text": value, **extra}


def code(value):
    return {"type": "code", "text": value, "language": "yaml"}


def test_large_code_stays_whole_with_its_introduction():
    big = "key: value\n" * 400
    chunks = chunk_page(make_page(text("x" * 1700), text("Apply this:"), code(big), text("after")))
    holders = [c for c in chunks if big in c.page_content]
    assert len(holders) == 1 and "Apply this:" in holders[0].page_content


def test_chunks_do_not_cross_sections():
    page = make_page(text("one"), text("two", heading_path=["H", "I"], anchor="i"))
    chunks = chunk_page(page)
    assert [(c.metadata["section"], c.metadata["url"]) for c in chunks] == [
        ("H", "https://x.test/a/#h"),
        ("H > I", "https://x.test/a/#i"),
    ]


def test_page_introduction_has_a_section_name():
    chunk = chunk_page(make_page(text("one", heading_path=[], anchor="")))[0]
    assert chunk.metadata["section"] == "Introduction"
    assert chunk.metadata["url"] == "https://x.test/a/"


def test_long_table_repeats_its_header():
    rows = "\n".join(f"| row{i} | {'v' * 60} |" for i in range(60))
    table = {"type": "table", "text": f"| K | V |\n| --- | --- |\n{rows}"}
    chunks = chunk_page(make_page(table))
    assert len(chunks) > 1
    assert all(c.page_content.partition(" | text: ")[2].startswith("| K | V |") and len(c.page_content) <= MAX_CHARS + 50 for c in chunks)


def test_ids_are_stable_and_unique():
    page = make_page(text("same"), text("other", heading_path=["Z"], anchor="z"), text("same"))
    first, second = chunk_page(page), chunk_page(page)
    assert first == second
    assert len({c.id for c in first}) == len(first) == 2  # An exact repeat is stored once.


def test_real_pages_lose_nothing():
    files = list((settings.data_dir / "pages").glob("*.json"))
    if not files:
        pytest.skip("run python -m app.scrape first")
    ids = []
    for file in files:
        page = json.loads(file.read_text("utf-8"))
        chunks = chunk_page(page)
        ids += [c.id for c in chunks]
        joined = "\n".join(c.page_content for c in chunks)
        for block in page["blocks"]:
            if block["type"] == "code":
                assert any(block["text"] in c.page_content for c in chunks)
            else:
                assert all(line in joined for line in block["text"].split("\n"))
    assert len(ids) == len(set(ids))
