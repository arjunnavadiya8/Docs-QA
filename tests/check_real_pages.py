"""Check cleaned output against the cached pages: python -m tests.check_real_pages

Uses Python's built-in HTML parser, not the one the cleaner uses, so a parsing
mistake in the cleaner cannot hide itself.
"""

import json
import re
import sys
from collections import Counter
from html.parser import HTMLParser

from app.config import settings

VOID = {"img", "br", "hr", "input", "meta", "link", "wbr", "source", "col"}
CLUTTER = re.compile(
    r"Was this page helpful|Last modified|Print entire section|copyCode|gtag|"
    r"Report a problem|to clipboard|Edit this page",
    re.IGNORECASE,
)


class CodeReader(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth, self.blocks = 0, []

    def handle_starttag(self, tag, attrs):
        if tag == "pre":
            self.depth += 1
            self.blocks.append("")

    def handle_endtag(self, tag):
        if tag == "pre":
            self.depth -= 1

    def handle_data(self, data):
        if self.depth:
            self.blocks[-1] += data


class WordReader(HTMLParser):
    """Words in the main content, minus the parts we remove on purpose."""

    SKIP_CLASS = ("nav-tabs", "copy-code-icon", "article-meta", "td-page-meta__lastmod")

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.text, self.skip = [], None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if self.skip:
            self.skip[1] += tag == self.skip[0]
        elif tag in ("script", "style", "button", "h1") or any(c in self.SKIP_CLASS for c in classes):
            self.skip = [tag, 1]

    def handle_endtag(self, tag):
        if self.skip and tag == self.skip[0]:
            self.skip[1] -= 1
            if not self.skip[1]:
                self.skip = None

    def handle_data(self, data):
        if not self.skip:
            self.text.append(data)


def words(text):
    return Counter(re.findall(r"[A-Za-z0-9]+", text))


def main():
    manifest = json.loads((settings.data_dir / "raw/manifest.json").read_text("utf-8"))["pages"]
    problems = total_code = 0
    for path in sorted((settings.data_dir / "pages").glob("*.json")):
        page = json.loads(path.read_text("utf-8"))
        html = (settings.data_dir / "raw" / manifest[page["url"]]["file"]).read_text("utf-8")
        main_html = html[html.index("<div class=td-content>") : html.index("<div id=pre-footer>")]

        reader = CodeReader()
        reader.feed(main_html)
        code = [b["text"] for b in page["blocks"] if b["type"] == "code"]
        exact = code == reader.blocks
        total_code += len(code)

        source = WordReader()
        source.feed(main_html)
        parts = [b["text"] for b in page["blocks"]]
        seen = []
        for block in page["blocks"]:
            for heading in block["heading_path"]:
                if (heading, block["anchor"]) not in seen:
                    seen.append((heading, block["anchor"]))
                    parts.append(heading)
        missing = words(" ".join(source.text)) - words(" ".join(parts))
        clutter = CLUTTER.findall(" ".join(parts))
        ok = exact and not missing and not clutter
        problems += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {path.stem}: {len(code)} code blocks, exact={exact}")
        if missing:
            print("     missing words:", dict(missing.most_common(15)))
        if clutter:
            print("     clutter:", clutter)
    print(f"\n{total_code} code blocks compared, {problems} pages with problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
