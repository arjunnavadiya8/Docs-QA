"""Group a cleaned page's blocks into chunks for retrieval.

A chunk never crosses a section boundary, so its source link is always exact.
Long sections are split between blocks. Code is never split and stays with the
text that introduces it, even if that makes a chunk larger than MAX_CHARS.
"""

import json
import uuid
from itertools import groupby

from langchain_core.documents import Document

from app.config import settings

MAX_CHARS = 1800


def chunk_page(page: dict) -> list[Document]:
    chunks: dict[str, Document] = {}  # By ID, which drops exact repeats.
    sections = groupby(page["blocks"], key=lambda b: (b["heading_path"], b["anchor"]))
    for (path, anchor), blocks in sections:
        heading = " > ".join([page["title"], *path])
        metadata = {
            "title": page["title"],
            # Text above a page's first heading has no section name.
            "section": " > ".join(path) or "Introduction",
            "url": page["url"] + (f"#{anchor}" if anchor else ""),
            "aliases": page.get("aliases", []),
        }
        for text in _split_section(list(blocks)):
            # The document format that gemini-embedding-2 expects.
            content = f"title: {heading} | text: {text}"
            # The ID depends on everything stored, so only real changes get a new ID.
            model = f"{settings.embedding_model}/{settings.embedding_dimensions}"
            key = json.dumps([model, content, metadata], sort_keys=True)
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, key))
            chunks[chunk_id] = Document(id=chunk_id, page_content=content, metadata=metadata)
    return list(chunks.values())


def _split_section(blocks: list[dict]) -> list[str]:
    chunks: list[str] = []
    current = ""
    for unit in _units(blocks):
        if current and len(current) + len(unit) > MAX_CHARS:
            chunks.append(current)
            current = ""
        current = f"{current}\n\n{unit}" if current else unit
    return [*chunks, current] if current else chunks


def _units(blocks: list[dict]) -> list[str]:
    """Pieces that must stay whole: a lead-in together with what it introduces."""
    units: list[str] = []
    lead_in = False  # The last unit ends with text that introduces the next block.
    for block in blocks:
        is_code = block["type"] == "code"
        pieces = [_render(block)] if is_code else _split_long(block)
        if units and (lead_in or is_code) and not (is_code and _ends_with_code(units[-1])):
            units[-1] += "\n\n" + pieces.pop(0)
        units.extend(pieces)
        lead_in = not is_code and block["text"].rstrip().endswith(":")
    return units


def _ends_with_code(unit: str) -> bool:
    return unit.endswith("```")


def _render(block: dict) -> str:
    text = block["text"]
    if block["type"] == "code":
        fence = "```"
        while fence in text:
            fence += "`"
        end = "" if text.endswith("\n") else "\n"
        text = f"{fence}{block.get('language', '')}\n{text}{end}{fence}"
    labels = [block.get("label"), f"{block['tab']} tab" if block.get("tab") else None]
    if block["type"] != "note" and block.get("note"):
        labels.append(block["note"])
    label = ", ".join(filter(None, labels))
    return f"{label}:\n{text}" if label else text


def _split_long(block: dict) -> list[str]:
    """Split an oversized list or table between lines, repeating table headers."""
    text = _render(block)
    if len(text) <= MAX_CHARS or block["type"] not in ("list", "table"):
        return [text]
    lines = block["text"].split("\n")
    header = lines[:2] if block["type"] == "table" else []
    pieces, current = [], list(header)
    for line in lines[len(header) :]:
        if len(current) > len(header) and len("\n".join([*current, line])) > MAX_CHARS:
            pieces.append(current)
            current = list(header)
        current.append(line)
    pieces.append(current)
    return [_render(block | {"text": "\n".join(piece)}) for piece in pieces]
