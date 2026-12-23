"""Turn a kubernetes.io docs page into ordered, structured blocks.

Block types: text, list, table, note, code. Each block records the headings it
sits under and the nearest heading anchor, so answers can link to a section.
"""

import hashlib
import json
import re

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

# Page clutter that sits inside the main content element.
CLUTTER = (
    "#pre-footer, script, style, noscript, button, iframe, "
    ".td-heading-self-link, .td-page-meta__lastmod, .copy-code-icon, "
    "header.article-meta, .td-toc, nav, hr"
)
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
# Elements that start a new block rather than flowing inside a sentence.
BLOCK_TAGS = HEADINGS | {
    "p", "div", "section", "article", "ul", "ol", "dl", "table", "pre",
    "blockquote", "details", "figure", "header", "main", "aside",
}  # fmt: skip


class CleanError(Exception):
    pass


def clean_page(html: bytes | str, url: str) -> dict:
    # lxml closes the unclosed <li> tags this site emits; html.parser nests them.
    soup = BeautifulSoup(html, "lxml")
    content = soup.select_one("div.td-content")
    if content is None:
        raise CleanError("main content element (div.td-content) not found")

    title_tag = content.find("h1") or soup.title
    title = _squash(title_tag.get_text()) if title_tag else url
    modified = content.select_one(".td-page-meta__lastmod")
    match = re.search(r"Last modified (\w+ \d+, \d{4})", modified.get_text()) if modified else None

    _label_code_samples(content)
    _label_tabs(content)
    for tag in content.select(CLUTTER):
        tag.decompose()

    walker = _Walker()
    walker.walk(content)
    walker.flush()
    if not walker.blocks:
        raise CleanError("page has no usable content")

    # Hash only what we keep, so navigation changes don't look like new content.
    payload = json.dumps([title, walker.blocks], ensure_ascii=False, sort_keys=True)
    return {
        "url": url,
        "title": title,
        "last_modified": match.group(1) if match else None,
        "content_hash": hashlib.sha256(payload.encode()).hexdigest(),
        "blocks": walker.blocks,
    }


def _label_code_samples(content: Tag) -> None:
    """Keep the file name shown above a code sample before its toolbar is removed."""
    for sample in content.select(".code-sample"):
        name = sample.select_one(".copy-code-icon code")
        pre = sample.find("pre")
        if name and pre:
            pre["data-label"] = _squash(name.get_text())


def _label_tabs(content: Tag) -> None:
    """Copy each tab's visible name onto its panel, then drop the tab bar."""
    for bar in content.select("ul.nav-tabs"):
        for button in bar.select("[data-bs-target]"):
            panel = content.find(id=button["data-bs-target"].lstrip("#"))
            if panel:
                panel["data-tab"] = _squash(button.get_text())
        bar.decompose()


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _inline(node) -> str:
    """Text of an inline node, with code in backticks and whitespace untouched."""
    if isinstance(node, Comment):
        return ""
    if isinstance(node, NavigableString):
        return str(node)
    if node.name in ("code", "tt", "kbd"):
        text = _squash(node.get_text())
        return f"`{text}`" if text else ""
    if node.name == "br":
        return " "
    if node.name == "img":
        return node.get("alt", "")
    return "".join(_inline(child) for child in node.children)


class _Walker:
    def __init__(self) -> None:
        self.blocks: list[dict] = []
        self.headings: list[tuple[int, str]] = []
        self.anchor = ""
        self.inline: list[str] = []
        self.lines: list[str] = []  # Pending list lines.
        self.prefix = ""  # Bullet waiting for the next text.
        self.indent = ""
        self.list_depth = 0
        self.note = ""
        self.tab = ""

    # --- output -----------------------------------------------------------
    def add(self, kind: str, text: str, **extra) -> None:
        block = {
            "type": kind,
            "text": text,
            "heading_path": [name for _, name in self.headings],
            "anchor": self.anchor,
        }
        if self.tab:
            block["tab"] = self.tab
        if self.note and kind != "note":
            block["note"] = self.note
        self.blocks.append(block | {k: v for k, v in extra.items() if v})

    def end_text(self) -> None:
        """Finish the current run of inline text."""
        text = _squash("".join(self.inline))
        self.inline = []
        if not text:
            return
        if self.list_depth:
            self.lines.append((self.prefix or self.indent) + text)
            self.prefix = ""
        elif self.note:
            self.add("note", f"{self.note}: {text}")
        else:
            self.add("text", text)

    def flush(self) -> None:
        self.end_text()
        if self.lines:
            text = "\n".join(self.lines)
            self.lines = []
            if self.note:
                self.add("note", f"{self.note}:\n{text}")
            else:
                self.add("list", text)

    # --- traversal --------------------------------------------------------
    def walk(self, node: Tag) -> None:
        for child in list(node.children):
            if isinstance(child, Tag) and (
                child.name in BLOCK_TAGS or child.find(list(BLOCK_TAGS))
            ):
                self.end_text()
                self.block(child)
                self.end_text()
            else:
                self.inline.append(_inline(child))

    def block(self, tag: Tag) -> None:
        classes = tag.get("class") or []
        if tag.name in HEADINGS:
            self.heading(tag)
        elif tag.name == "pre":
            self.code(tag)
        elif tag.name == "table":
            self.table(tag)
        elif tag.name in ("ul", "ol"):
            self.list(tag)
        elif tag.name == "dl":
            self.definitions(tag)
        elif "alert" in classes:
            self.alert(tag)
        elif "feature-state-notice" in classes:
            self.flush()
            self.add("note", _squash(_inline(tag)))
        elif "section-index" in classes:
            self.section_index(tag)
        elif tag.get("data-tab"):
            self.flush()
            outer, self.tab = self.tab, tag["data-tab"]
            self.walk(tag)
            self.flush()
            self.tab = outer
        else:
            self.walk(tag)

    def heading(self, tag: Tag) -> None:
        self.flush()
        text = _squash(tag.get_text())
        if tag.name == "h1" or not text:
            return  # The page title is stored once, on the page.
        level = int(tag.name[1])
        self.headings = [h for h in self.headings if h[0] < level] + [(level, text)]
        self.anchor = tag.get("id") or self.anchor

    def code(self, tag: Tag) -> None:
        self.flush()
        code = tag.find("code") or tag
        # Exact text: never strip, squash or re-indent code.
        self.add(
            "code",
            code.get_text(),
            language=code.get("data-lang"),
            label=tag.get("data-label"),
        )

    def list(self, tag: Tag) -> None:
        if not self.list_depth:
            self.flush()
        outer_indent, outer_prefix = self.indent, self.prefix
        self.list_depth += 1
        number = int(tag.get("start", 1)) if tag.name == "ol" else None
        base = outer_indent
        for item in tag.find_all("li", recursive=False):
            marker = f"{number}. " if number is not None else "- "
            self.prefix = base + marker
            self.indent = base + "  "
            self.walk(item)
            self.end_text()
            if number is not None:
                number += 1
        self.indent, self.prefix = outer_indent, outer_prefix if not self.lines else ""
        self.list_depth -= 1
        if not self.list_depth:
            self.flush()
            self.prefix = self.indent = ""

    def definitions(self, tag: Tag) -> None:
        if not self.list_depth:
            self.flush()
        outer = self.indent
        self.list_depth += 1
        for item in tag.find_all(["dt", "dd"], recursive=False):
            self.prefix = outer + ("- " if item.name == "dt" else "  ")
            self.indent = outer + "  "
            self.walk(item)
            self.end_text()
        self.indent, self.prefix = outer, ""
        self.list_depth -= 1
        if not self.list_depth:
            self.flush()

    def table(self, tag: Tag) -> None:
        self.flush()
        rows = [
            [_squash(_inline(cell)).replace("|", "\\|") for cell in row.find_all(["th", "td"])]
            for row in tag.find_all("tr")
        ]
        rows = [row for row in rows if any(row)]
        if not rows:
            return
        width = max(map(len, rows))
        lines = ["| " + " | ".join(row + [""] * (width - len(row))) + " |" for row in rows]
        lines.insert(1, "|" + " --- |" * width)
        caption = tag.find("caption")
        self.add("table", "\n".join(lines), label=_squash(caption.get_text()) if caption else None)

    def alert(self, tag: Tag) -> None:
        """Note/Caution/Warning boxes. Their <h4> is a label, not a section."""
        self.flush()
        label = tag.find(class_="alert-heading")
        name = _squash(label.get_text()).rstrip(":") if label else "Note"
        if label:
            label.decompose()
        outer = (self.note, self.list_depth, self.indent, self.prefix)
        self.note, self.list_depth, self.indent, self.prefix = name or "Note", 0, "", ""
        self.walk(tag)
        self.flush()
        self.note, self.list_depth, self.indent, self.prefix = outer

    def section_index(self, tag: Tag) -> None:
        """Child-page listings: either titled entries or a plain list."""
        self.flush()
        if not tag.select_one(".entry"):
            self.walk(tag)
            self.flush()
            return
        lines = []
        for entry in tag.select(".entry"):
            name = entry.find(list(HEADINGS))
            summary = entry.find("p")
            line = "- " + (_squash(name.get_text()) if name else "")
            if summary and _squash(summary.get_text()):
                line += ": " + _squash(_inline(summary))
            lines.append(line)
        if lines:
            self.add("list", "\n".join(lines))
