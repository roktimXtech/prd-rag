"""Tests for chunking (Epic 2).

Run with:  uv run pytest tests/test_chunking.py -v
"""

import pytest

DEMO_PDF = "./data/raw/demo_prd.pdf"


def h(text, level, page=1):
    return {"text": text, "type": "heading", "page": page, "level": level}


def body(text, page=1):
    return {"text": text, "type": "body", "page": page}


# ---------------------------------------------------------------------------
# Epic 2, Task 1: chunk data structure + heading levels/paths
# ---------------------------------------------------------------------------


@pytest.mark.e2task1
def test_heading_levels_follow_font_size_rank():
    from src.ingestion import _heading_levels

    def w(size, bold=False):
        return {"text": "x", "size": size, "fontname": "Helvetica-Bold" if bold else "Helvetica"}

    words = [w(10), w(10), w(10), w(18), w(14), w(14.0001), w(10, bold=True)]
    assert _heading_levels(words, 10.0) == {18.0: 1, 14.0: 2, 10.0: 3}


@pytest.mark.e2task1
def test_group_words_without_levels_adds_no_level_key():
    """Callers that don't pass levels (older tests, tooling) get the old block shape."""
    from src.ingestion import _group_words

    words = [{"text": "Title", "size": 18.0, "fontname": "Helvetica"}]
    assert _group_words(words, 10.0, 1) == [{"text": "Title", "type": "heading", "page": 1}]


@pytest.mark.e2task1
def test_demo_heading_levels():
    from src.ingestion import extract_structured

    levels = {b["text"]: b["level"] for b in extract_structured(DEMO_PDF) if b["type"] == "heading"}
    assert levels["1. Overview"] == 1
    assert levels["4. Functional Requirements"] == 1
    assert levels["4.1 Notification Sending"] == 2
    assert levels["5.4 NotificationLog"] == 2
    assert set(levels.values()) == {1, 2}


@pytest.mark.e2task1
def test_heading_paths_nest_and_close_sections():
    from src.chunking import heading_paths

    blocks = [
        h("4. Functional", 1), h("4.1 Sending", 2), body("a"),
        h("4.2 Templates", 2), body("b"),
        h("5. Data", 1), body("c"),
    ]
    assert heading_paths(blocks) == [
        ["4. Functional"],
        ["4. Functional", "4.1 Sending"],
        ["4. Functional", "4.1 Sending"],
        ["4. Functional", "4.2 Templates"],
        ["4. Functional", "4.2 Templates"],
        ["5. Data"],
        ["5. Data"],
    ]


@pytest.mark.e2task1
def test_heading_paths_handle_skipped_levels():
    """A level-3 heading straight under level 1, then a level 2, closes the level 3."""
    from src.chunking import heading_paths

    blocks = [h("A", 1), h("A.x.y", 3), body("t"), h("A.2", 2), body("u")]
    assert heading_paths(blocks)[2] == ["A", "A.x.y"]
    assert heading_paths(blocks)[4] == ["A", "A.2"]


@pytest.mark.e2task1
def test_text_before_any_heading_has_an_empty_path():
    from src.chunking import heading_paths

    assert heading_paths([body("preamble"), h("1. Intro", 1)]) == [[], ["1. Intro"]]


@pytest.mark.e2task1
def test_heading_without_level_nests_under_open_heading():
    from src.chunking import heading_paths

    blocks = [h("Top", 1), {"text": "Sub", "type": "heading", "page": 1}, body("x")]
    assert heading_paths(blocks)[2] == ["Top", "Sub"]


@pytest.mark.e2task1
def test_demo_paths_carry_across_page_breaks():
    from src.chunking import heading_paths
    from src.ingestion import extract_structured

    blocks = extract_structured(DEMO_PDF)
    paths = heading_paths(blocks)
    by_text = {b["text"]: p for b, p in zip(blocks, paths)}

    sending = next(b["text"] for b in blocks if b["text"].startswith("Developers can send"))
    assert by_text[sending] == ["4. Functional Requirements", "4.1 Notification Sending"]

    overview = next(b["text"] for b in blocks if b["text"].startswith("NotifyHub is a"))
    assert by_text[overview] == ["1. Overview"], "title/subtitle must be closed by '1. Overview'"

    log_table = [p for b, p in zip(blocks, paths) if b["type"] == "table"][-1]
    assert log_table == ["5. Data Requirements", "5.4 NotificationLog"]  # table is on page 4


@pytest.mark.e2task1
def test_chunk_id_is_deterministic_readable_and_content_sensitive():
    from src.chunking import make_chunk_id

    a = make_chunk_id("data/raw/demo_prd.pdf", 7, "hello")
    assert a == make_chunk_id("data/raw/demo_prd.pdf", 7, "hello")
    assert a.startswith("demo_prd:0007:") and len(a.split(":")[2]) == 8
    assert a != make_chunk_id("data/raw/demo_prd.pdf", 7, "hello!")
    assert a != make_chunk_id("data/raw/demo_prd.pdf", 8, "hello")


@pytest.mark.e2task1
def test_make_chunk_normalises_metadata():
    from src.chunking import make_chunk

    path = ["5. Data"]
    c = make_chunk("data/raw/demo_prd.pdf", 0, "text", pages=[4, 3, 3], heading_path=path)
    assert set(c) == {"chunk_id", "text", "kind", "source", "pages", "heading_path"}
    assert c["source"] == "demo_prd.pdf"
    assert c["pages"] == [3, 4]
    assert c["kind"] == "text"
    path.append("mutated")
    assert c["heading_path"] == ["5. Data"], "chunk must not share the caller's list"


@pytest.mark.e2task1
def test_embedding_text_prepends_heading_path():
    from src.chunking import embedding_text, make_chunk

    c = make_chunk("x.pdf", 0, "Developers can send...", [2], ["4. Functional", "4.1 Sending"])
    assert embedding_text(c) == "4. Functional > 4.1 Sending\n\nDevelopers can send..."
    assert embedding_text(make_chunk("x.pdf", 1, "preamble", [1], [])) == "preamble"
