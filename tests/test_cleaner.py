import pytest

from app.cleaner import CleanError, clean_page


def page(body, outside=""):
    return clean_page(
        f"<html><body>{outside}<div class=td-content><h1>Title</h1>{body}</div></body></html>",
        "https://example.test/docs/x/",
    )


def blocks(body):
    return [(b["type"], b["text"]) for b in page(body)["blocks"]]


def test_highlighted_code_is_exact():
    result = page(
        "<pre><code data-lang=yaml><span>a</span><span>:</span>\n"
        "  <span>b</span>: &lt;x&gt; &amp; <span>'1'</span>  \n\n</code></pre>"
    )
    assert result["blocks"][0]["text"] == "a:\n  b: <x> & '1'  \n\n"
    assert result["blocks"][0]["language"] == "yaml"


def test_heading_path_and_anchor():
    result = page("<h2 id=a>A</h2><h3 id=b>B</h3><p>one</p><h2 id=c>C</h2><p>two</p>")
    one, two = result["blocks"]
    assert (one["heading_path"], one["anchor"]) == (["A", "B"], "b")
    assert (two["heading_path"], two["anchor"]) == (["C"], "c")


def test_note_heading_is_not_a_section():
    result = page(
        "<h2 id=a>A</h2><div class='alert alert-info'><h4 class=alert-heading>Caution:</h4>"
        "Careful.</div><p>after</p>"
    )
    assert result["blocks"][0]["text"] == "Caution: Careful."
    assert result["blocks"][1]["heading_path"] == ["A"]


def test_code_inside_list_keeps_order_and_numbering():
    assert blocks("<ol><li><p>Run:</p><pre><code>go\n</code></pre></li><li>Done</li></ol>") == [
        ("list", "1. Run:"),
        ("code", "go\n"),
        ("list", "2. Done"),
    ]


def test_nested_list():
    assert blocks("<ul><li>a<ul><li>b</li></ul></li><li>c</li></ul>") == [
        ("list", "- a\n  - b\n- c")
    ]


def test_table():
    assert blocks("<table><tr><th>K</th><th>V</th></tr><tr><td>a|b</td><td>1</td></tr></table>") == [
        ("table", "| K | V |\n| --- | --- |\n| a\\|b | 1 |")
    ]


def test_tab_names_are_kept_and_tab_bar_removed():
    result = page(
        "<ul class='nav nav-tabs'><li><button data-bs-target=#t1>GCP</button>"
        "<li><button data-bs-target=#t2>AWS</button></ul>"
        "<div id=t1><pre><code>g</code></pre></div><div id=t2><pre><code>a</code></pre></div>"
    )
    assert [(b["text"], b["tab"]) for b in result["blocks"]] == [("g", "GCP"), ("a", "AWS")]


def test_code_sample_file_name():
    result = page(
        "<div class=code-sample><div class=copy-code-icon><a><code>pods/x.yaml</code></a></div>"
        "<pre><code>k: v</code></pre></div>"
    )
    assert [(b["text"], b["label"]) for b in result["blocks"]] == [("k: v", "pods/x.yaml")]


@pytest.mark.parametrize(
    "listing",
    [
        "<div class=entry><h5><a>Child</a></h5><p>About it.</p></div>",
        "<ul><li><a>Child: About it.</a></li></ul>",
    ],
)
def test_both_section_index_forms(listing):
    assert blocks(f"<div class=section-index>{listing}</div>") == [("list", "- Child: About it.")]


def test_hash_ignores_clutter_but_not_content():
    base = page("<p>x</p>", outside="<nav>old menu</nav>")
    nav_changed = page("<p>x</p><div id=pre-footer>Helpful?</div>", outside="<nav>new</nav>")
    text_changed = page("<p>y</p>")
    assert base["content_hash"] == nav_changed["content_hash"] != text_changed["content_hash"]


def test_missing_content_is_an_error():
    with pytest.raises(CleanError):
        clean_page("<html><body><p>login</p></body></html>", "https://example.test/")
