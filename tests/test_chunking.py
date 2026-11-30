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


# ---------------------------------------------------------------------------
# Epic 2, Task 2: fixed-size chunking with overlap (baseline)
# ---------------------------------------------------------------------------

# Conservative chars-per-token for MiniLM's 256-token input limit (see
# DEFAULT_CHUNK_SIZE). Epic 3 replaces this estimate with the real tokenizer.
WORST_CASE_CHARS_PER_TOKEN = 3
MODEL_MAX_TOKENS = 256


@pytest.fixture(scope="module")
def demo_blocks():
    from src.ingestion import extract_structured

    return extract_structured(DEMO_PDF)


@pytest.fixture(scope="module")
def fixed_chunks(demo_blocks):
    from src.chunking import fixed_size_chunks

    return fixed_size_chunks(demo_blocks, DEMO_PDF)


def _long_doc(n_words=400):
    """One page of numbered words: easy to check nothing is lost or split."""
    return [body(" ".join(f"w{i}" for i in range(n_words)))]


@pytest.mark.e2task2
@pytest.mark.parametrize("size,overlap", [(0, 0), (-5, 0), (100, 100), (100, 150), (100, -1)])
def test_invalid_size_or_overlap_is_rejected(size, overlap):
    from src.chunking import fixed_size_chunks

    with pytest.raises(ValueError):
        fixed_size_chunks([body("x")], "x.pdf", chunk_size=size, overlap=overlap)


@pytest.mark.e2task2
def test_empty_document_gives_no_chunks():
    from src.chunking import fixed_size_chunks

    assert fixed_size_chunks([], "x.pdf") == []


@pytest.mark.e2task2
def test_short_document_is_one_chunk():
    from src.chunking import fixed_size_chunks

    (c,) = fixed_size_chunks([h("1. Intro", 1), body("Short.")], "x.pdf")
    assert c["text"] == "1. Intro\n\nShort."
    assert c["heading_path"] == ["1. Intro"]


@pytest.mark.e2task2
@pytest.mark.parametrize("size,overlap", [(50, 0), (50, 10), (120, 30), (600, 100)])
def test_no_chunk_exceeds_chunk_size(size, overlap):
    from src.chunking import fixed_size_chunks

    chunks = fixed_size_chunks(_long_doc(), "x.pdf", chunk_size=size, overlap=overlap)
    assert all(len(c["text"]) <= size for c in chunks)


@pytest.mark.e2task2
def test_words_are_never_split():
    from src.chunking import fixed_size_chunks

    vocab = {f"w{i}" for i in range(400)}
    for c in fixed_size_chunks(_long_doc(), "x.pdf", chunk_size=50, overlap=15):
        assert set(c["text"].split()) <= vocab, f"split word in {c['text']!r}"


@pytest.mark.e2task2
def test_no_text_is_lost_between_chunks():
    from src.chunking import fixed_size_chunks

    seen = set()
    for c in fixed_size_chunks(_long_doc(), "x.pdf", chunk_size=50, overlap=0):
        seen |= set(c["text"].split())
    assert seen == {f"w{i}" for i in range(400)}


@pytest.mark.e2task2
def test_zero_overlap_repeats_nothing():
    from src.chunking import fixed_size_chunks

    words = [w for c in fixed_size_chunks(_long_doc(), "x.pdf", 50, 0) for w in c["text"].split()]
    assert len(words) == len(set(words)) == 400


@pytest.mark.e2task2
def test_consecutive_chunks_overlap():
    """The start of each chunk repeats text from the end of the previous one."""
    from src.chunking import fixed_size_chunks

    chunks = fixed_size_chunks(_long_doc(), "x.pdf", chunk_size=100, overlap=30)
    for prev, nxt in zip(chunks, chunks[1:]):
        shared = set(prev["text"].split()[-6:]) & set(nxt["text"].split()[:6])
        assert shared, f"no overlap between {prev['text'][-40:]!r} and {nxt['text'][:40]!r}"


@pytest.mark.e2task2
def test_overlap_never_exceeds_the_requested_amount():
    from src.chunking import fixed_size_chunks

    chunks = fixed_size_chunks(_long_doc(), "x.pdf", chunk_size=100, overlap=30)
    for prev, nxt in zip(chunks, chunks[1:]):
        shared = [w for w in nxt["text"].split() if w in set(prev["text"].split())]
        assert len(" ".join(shared)) <= 30


@pytest.mark.e2task2
def test_overlong_single_word_gets_a_hard_cut_and_terminates():
    from src.chunking import fixed_size_chunks

    chunks = fixed_size_chunks([body("x" * 250)], "x.pdf", chunk_size=100, overlap=20)
    assert all(len(c["text"]) <= 100 for c in chunks)
    assert "".join(c["text"] for c in chunks).count("x") >= 250


@pytest.mark.e2task2
def test_chunk_ids_are_sequential_and_unique(fixed_chunks):
    ids = [c["chunk_id"] for c in fixed_chunks]
    assert len(ids) == len(set(ids))
    assert [int(i.split(":")[1]) for i in ids] == list(range(len(ids)))


@pytest.mark.e2task2
def test_chunking_is_deterministic(demo_blocks, fixed_chunks):
    from src.chunking import fixed_size_chunks

    assert fixed_size_chunks(demo_blocks, DEMO_PDF) == fixed_chunks


@pytest.mark.e2task2
def test_demo_chunks_cover_every_page(fixed_chunks):
    assert sorted({p for c in fixed_chunks for p in c["pages"]}) == [1, 2, 3, 4, 5]


@pytest.mark.e2task2
def test_chunk_spanning_a_page_break_lists_both_pages(fixed_chunks):
    assert any(len(c["pages"]) > 1 for c in fixed_chunks)
    for c in fixed_chunks:
        assert c["pages"] == sorted(set(c["pages"]))


@pytest.mark.e2task2
def test_demo_chunks_stay_under_the_embedding_model_limit(fixed_chunks):
    """Estimated tokens of what we'll embed (header + text) must fit in 256."""
    from src.chunking import embedding_text

    for c in fixed_chunks:
        est = len(embedding_text(c)) / WORST_CASE_CHARS_PER_TOKEN
        assert est <= MODEL_MAX_TOKENS, f"{c['chunk_id']} ~{est:.0f} tokens"


@pytest.mark.e2task2
def test_heading_path_is_the_section_the_chunk_starts_in():
    from src.chunking import fixed_size_chunks

    blocks = [h("A", 1), body("a " * 40), h("B", 1), body("b " * 40)]
    chunks = fixed_size_chunks(blocks, "x.pdf", chunk_size=60, overlap=0)
    assert chunks[0]["heading_path"] == ["A"]
    assert chunks[-1]["heading_path"] == ["B"]


@pytest.mark.e2task2
def test_kind_is_table_only_when_the_chunk_is_purely_table():
    from src.chunking import fixed_size_chunks

    table = {"text": "| A |\n| --- |\n| 1 |", "type": "table", "page": 1, "rows": [["A"], ["1"]]}
    (only_table,) = fixed_size_chunks([table], "x.pdf")
    (mixed,) = fixed_size_chunks([body("intro"), table], "x.pdf")
    assert only_table["kind"] == "table"
    assert mixed["kind"] == "text"


# ---------------------------------------------------------------------------
# Epic 2, Task 3: heading-aware chunking
# ---------------------------------------------------------------------------


def table(text="| A |\n| --- |\n| 1 |", page=1):
    return {"text": text, "type": "table", "page": page, "rows": [["A"], ["1"]]}


@pytest.fixture(scope="module")
def section_chunks(demo_blocks):
    from src.chunking import heading_aware_chunks

    return heading_aware_chunks(demo_blocks, DEMO_PDF)


def _summary(chunks):
    return [(c["kind"], c["heading_path"], c["text"]) for c in chunks]


@pytest.mark.e2task3
def test_invalid_sizes_are_rejected():
    from src.chunking import heading_aware_chunks

    with pytest.raises(ValueError):
        heading_aware_chunks([body("x")], "x.pdf", chunk_size=100, overlap=100)


@pytest.mark.e2task3
def test_empty_document_gives_no_chunks():
    from src.chunking import heading_aware_chunks

    assert heading_aware_chunks([], "x.pdf") == []


@pytest.mark.e2task3
def test_each_small_section_is_its_own_chunk():
    """Short sibling sections are NOT merged, even though they'd fit together."""
    from src.chunking import heading_aware_chunks

    blocks = [h("4. Func", 1), h("4.1 Send", 2), body("a"), h("4.2 Tmpl", 2), body("b")]
    assert _summary(heading_aware_chunks(blocks, "x.pdf")) == [
        ("text", ["4. Func", "4.1 Send"], "a"),
        ("text", ["4. Func", "4.2 Tmpl"], "b"),
    ]


@pytest.mark.e2task3
def test_heading_text_lives_in_the_path_not_the_chunk_text():
    from src.chunking import embedding_text, heading_aware_chunks

    (c,) = heading_aware_chunks([h("1. Overview", 1), body("NotifyHub is...")], "x.pdf")
    assert c["text"] == "NotifyHub is..."
    assert embedding_text(c) == "1. Overview\n\nNotifyHub is..."


@pytest.mark.e2task3
def test_consecutive_body_blocks_in_a_section_merge():
    from src.chunking import heading_aware_chunks

    (c,) = heading_aware_chunks([h("S", 1), body("one", 1), body("two", 2)], "x.pdf")
    assert c["text"] == "one\n\ntwo"
    assert c["pages"] == [1, 2]


@pytest.mark.e2task3
def test_long_section_is_split_within_the_section_only():
    from src.chunking import heading_aware_chunks

    long_text = " ".join(f"w{i}" for i in range(100))
    blocks = [h("A", 1), body(long_text), h("B", 1), body("short")]
    chunks = heading_aware_chunks(blocks, "x.pdf", chunk_size=120, overlap=20)
    a_chunks = [c for c in chunks if c["heading_path"] == ["A"]]
    assert len(a_chunks) > 1
    assert all(len(c["text"]) <= 120 for c in chunks)
    assert all("short" not in c["text"] for c in a_chunks), "split leaked into next section"
    assert chunks[-1]["heading_path"] == ["B"] and chunks[-1]["text"] == "short"
    # overlap still applies inside the section
    assert set(a_chunks[0]["text"].split()[-4:]) & set(a_chunks[1]["text"].split()[:4])


@pytest.mark.e2task3
def test_table_is_its_own_chunk_between_prose():
    from src.chunking import heading_aware_chunks

    blocks = [h("S", 1), body("before"), table(), body("after")]
    assert [(c["kind"], c["text"]) for c in heading_aware_chunks(blocks, "x.pdf")] == [
        ("text", "before"),
        ("table", "| A |\n| --- |\n| 1 |"),
        ("text", "after"),
    ]


@pytest.mark.e2task3
def test_empty_leaf_heading_becomes_a_chunk_but_parent_heading_does_not():
    from src.chunking import heading_aware_chunks

    blocks = [h("Title", 1), h("Subtitle", 2), h("1. Intro", 1), h("1.1 Sub", 2), body("x"), h("2. Last", 1)]
    assert _summary(heading_aware_chunks(blocks, "x.pdf")) == [
        ("text", ["Title", "Subtitle"], "Subtitle"),   # nothing under it -> kept
        ("text", ["1. Intro", "1.1 Sub"], "x"),          # "1. Intro" is a parent -> path only
        ("text", ["2. Last"], "2. Last"),                # last block of the document
    ]


@pytest.mark.e2task3
def test_text_before_the_first_heading_is_kept_with_empty_path():
    from src.chunking import heading_aware_chunks

    chunks = heading_aware_chunks([body("preamble"), h("1. A", 1), body("a")], "x.pdf")
    assert _summary(chunks)[0] == ("text", [], "preamble")


@pytest.mark.e2task3
def test_demo_produces_one_chunk_per_section(section_chunks):
    assert [(c["kind"], c["heading_path"][-1]) for c in section_chunks] == [
        ("text", "NotifyHub — Unified Notification Service"),
        ("text", "1. Overview"),
        *[("text", "2. Goals")] * 4,  # one chunk per bullet item
        ("text", "3. User Roles"),
        ("table", "3.1 Role Permissions"),
        ("text", "4.1 Notification Sending"),
        ("text", "4.2 Notification Templates"),
        ("text", "4.3 User Preferences"),
        ("text", "4.4 Delivery Tracking"),
        ("text", "5. Data Requirements"),
        ("table", "5.1 User"),
        ("table", "5.2 NotificationPreference"),
        ("table", "5.3 Template"),
        ("table", "5.4 NotificationLog"),
        *[("text", "6. Non-Functional Requirements")] * 4,
        ("text", "7. Out of Scope"),
    ]


@pytest.mark.e2task3
def test_demo_every_non_heading_block_lands_whole_in_exactly_one_chunk(demo_blocks, section_chunks):
    """Baseline flaw fixed: no paragraph or table is cut, nothing is duplicated."""
    for b in demo_blocks:
        if b["type"] == "heading":
            continue
        holders = [c for c in section_chunks if b["text"] in c["text"]]
        assert len(holders) == 1, f"{b['text'][:40]!r} is in {len(holders)} chunks"


@pytest.mark.e2task3
def test_demo_table_chunks_are_exactly_the_tables(demo_blocks, section_chunks):
    """Baseline flaw fixed: no table is cut mid-row or mixed with prose."""
    assert [c["text"] for c in section_chunks if c["kind"] == "table"] == [
        b["text"] for b in demo_blocks if b["type"] == "table"
    ]


@pytest.mark.e2task3
def test_demo_template_fields_are_labelled_template(section_chunks):
    """Baseline flaw fixed: the baseline filed Template fields under 5.2."""
    for c in section_chunks:
        if "Human-readable template name" in c["text"]:
            assert c["heading_path"] == ["5. Data Requirements", "5.3 Template"]


@pytest.mark.e2task3
def test_demo_cross_page_table_keeps_its_page_3_heading(section_chunks):
    log = next(c for c in section_chunks if "attempt_count" in c["text"])
    assert log["pages"] == [4]
    assert log["heading_path"] == ["5. Data Requirements", "5.4 NotificationLog"]


@pytest.mark.e2task3
def test_demo_section_chunks_fit_size_and_model_limit(section_chunks):
    from src.chunking import DEFAULT_CHUNK_SIZE, embedding_text

    for c in section_chunks:
        assert len(c["text"]) <= DEFAULT_CHUNK_SIZE
        assert len(embedding_text(c)) / WORST_CASE_CHARS_PER_TOKEN <= MODEL_MAX_TOKENS


@pytest.mark.e2task3
def test_demo_ids_sequential_and_deterministic(demo_blocks, section_chunks):
    from src.chunking import heading_aware_chunks

    assert [int(c["chunk_id"].split(":")[1]) for c in section_chunks] == list(range(22))
    assert heading_aware_chunks(demo_blocks, DEMO_PDF) == section_chunks


# ---------------------------------------------------------------------------
# Epic 2, Task 4: table chunking (whole vs. split by row)
# ---------------------------------------------------------------------------

HEADER = ["Field", "Type", "Description"]


def big_table(n_rows=40, page=3):
    from src.ingestion import table_to_markdown

    rows = [HEADER] + [[f"field_{i}", "String", f"Description of field number {i}"] for i in range(n_rows)]
    return {"text": table_to_markdown(rows), "type": "table", "page": page, "rows": rows}


def _body_lines(piece):
    """Data rows of a Markdown table piece (skip header + separator)."""
    return piece.splitlines()[2:]


@pytest.mark.e2task4
def test_table_that_fits_is_returned_whole_and_unchanged():
    from src.chunking import table_pieces

    t = big_table(3)
    assert table_pieces(t, chunk_size=600) == [t["text"]]


@pytest.mark.e2task4
def test_big_table_splits_into_pieces_within_size():
    from src.chunking import table_pieces

    pieces = table_pieces(big_table(40), chunk_size=600)
    assert len(pieces) > 1
    assert all(len(p) <= 600 for p in pieces)


@pytest.mark.e2task4
def test_every_piece_repeats_the_header_and_separator():
    from src.chunking import table_pieces

    for p in table_pieces(big_table(40), chunk_size=600):
        assert p.splitlines()[:2] == ["| Field | Type | Description |", "| --- | --- | --- |"]


@pytest.mark.e2task4
def test_rows_are_never_cut_and_each_appears_once_in_order():
    from src.chunking import table_pieces
    from src.ingestion import table_to_markdown

    t = big_table(40)
    expected = table_to_markdown(t["rows"]).splitlines()[2:]
    got = [line for p in table_pieces(t, chunk_size=600) for line in _body_lines(p)]
    assert got == expected  # whole rows, no duplicates, no gaps, original order


@pytest.mark.e2task4
def test_pieces_are_packed_greedily():
    """Each piece except the last is full: adding its next row would overflow."""
    from src.chunking import table_pieces
    from src.ingestion import table_to_markdown

    t = big_table(40)
    pieces = table_pieces(t, chunk_size=600)
    body_rows = t["rows"][1:]
    used = 0
    for p in pieces[:-1]:
        n = len(_body_lines(p))
        used += n
        assert len(table_to_markdown([HEADER, *body_rows[used - n:used + 1]])) > 600


@pytest.mark.e2task4
def test_oversized_single_row_falls_back_to_text_windows_with_warning(caplog):
    from src.chunking import table_pieces
    from src.ingestion import table_to_markdown

    rows = [HEADER, ["ok", "String", "short"], ["huge", "Text", "word " * 200]]
    t = {"text": table_to_markdown(rows), "type": "table", "page": 1, "rows": rows}
    pieces = table_pieces(t, chunk_size=200, overlap=20)
    assert all(len(p) <= 200 for p in pieces)
    assert pieces[0] == table_to_markdown(rows[:2])  # normal rows still a proper table
    assert any("too long" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")
    assert sum(p.count("word") for p in pieces) >= 200  # content kept, not dropped


@pytest.mark.e2task4
def test_table_block_without_rows_falls_back_to_text_windows():
    from src.chunking import table_pieces

    t = {"text": "| a |\n" * 100, "type": "table", "page": 1}
    pieces = table_pieces(t, chunk_size=120, overlap=0)
    assert len(pieces) > 1 and all(len(p) <= 120 for p in pieces)


@pytest.mark.e2task4
def test_split_table_chunks_share_path_page_and_kind():
    from src.chunking import heading_aware_chunks

    blocks = [h("5. Data", 1), h("5.9 Big", 2), big_table(40, page=7), body("after")]
    chunks = heading_aware_chunks(blocks, "x.pdf")
    tables = [c for c in chunks if c["kind"] == "table"]
    assert len(tables) > 1
    assert all(c["heading_path"] == ["5. Data", "5.9 Big"] and c["pages"] == [7] for c in tables)
    assert chunks[-1]["text"] == "after"
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


@pytest.mark.e2task4
def test_demo_tables_stay_whole_at_default_size(demo_blocks, section_chunks):
    assert sum(c["kind"] == "table" for c in section_chunks) == 5


@pytest.mark.e2task4
def test_demo_log_table_splits_with_header_at_small_size(demo_blocks):
    """Real data: force a split of the 450-char NotificationLog table."""
    from src.chunking import heading_aware_chunks

    chunks = heading_aware_chunks(demo_blocks, DEMO_PDF, chunk_size=250, overlap=40)
    log = [c for c in chunks if c["heading_path"][-1] == "5.4 NotificationLog"]
    assert len(log) == 3
    assert all(c["text"].startswith("| Field | Type | Description |") for c in log)
    fields = [line.split("|")[1].strip() for c in log for line in _body_lines(c["text"])]
    assert fields == ["id", "user_id", "template_id", "channel", "status", "attempt_count", "created_at"]


# ---------------------------------------------------------------------------
# Epic 4 retrieval fix: one chunk per bullet item
# ---------------------------------------------------------------------------


def item(text, page=1):
    return {"text": text, "type": "body", "page": page, "list_item": True}


@pytest.mark.e2task3
def test_each_list_item_is_its_own_chunk_and_prose_stays_separate():
    from src.chunking import heading_aware_chunks

    blocks = [h("6. NFR", 1), body("intro"), item("500 rps"), item("PII encrypted"), body("outro")]
    assert [(c["text"], c["heading_path"]) for c in heading_aware_chunks(blocks, "x.pdf")] == [
        ("intro", ["6. NFR"]),
        ("500 rps", ["6. NFR"]),
        ("PII encrypted", ["6. NFR"]),
        ("outro", ["6. NFR"]),
    ]


@pytest.mark.e2task3
def test_long_list_item_is_still_windowed_to_size():
    from src.chunking import heading_aware_chunks

    long_item = item(" ".join(f"w{i}" for i in range(100)))
    chunks = heading_aware_chunks([h("S", 1), long_item], "x.pdf", chunk_size=120, overlap=20)
    assert len(chunks) > 1 and all(len(c["text"]) <= 120 for c in chunks)


@pytest.mark.e2task3
def test_fixed_size_baseline_ignores_list_items():
    """The baseline stays structure-blind: items are joined like any other text."""
    from src.chunking import fixed_size_chunks

    (c,) = fixed_size_chunks([h("S", 1), item("a"), item("b")], "x.pdf")
    assert c["text"] == "S\n\na\n\nb"
