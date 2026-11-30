"""Tests for the ingestion module.

Run with:  uv run pytest tests/test_ingestion.py -v
"""

import inspect
from collections import Counter

import pytest

DEMO_PDF = "./data/raw/demo_prd.pdf"
EDGE_PDF = "./data/raw/edge_case_test.pdf"


@pytest.mark.task1
def test_ingestion_module_imports():
    """The ingestion module must be importable as a package member."""
    import src.ingestion  # noqa: F401


@pytest.mark.task1
def test_extract_text_exists_and_is_callable():
    from src.ingestion import extract_text

    assert callable(extract_text)


@pytest.mark.task1
def test_extract_structured_exists_and_is_callable():
    from src.ingestion import extract_structured

    assert callable(extract_structured)


@pytest.mark.task1
def test_extract_text_takes_one_filepath_argument():
    from src.ingestion import extract_text

    params = list(inspect.signature(extract_text).parameters)
    assert params == ["filepath"], f"expected one param named 'filepath', got {params}"


@pytest.mark.task1
def test_extract_structured_takes_one_filepath_argument():
    from src.ingestion import extract_structured

    params = list(inspect.signature(extract_structured).parameters)
    assert params == ["filepath"], f"expected one param named 'filepath', got {params}"


@pytest.mark.task1
def test_extract_text_is_annotated_str_to_str():
    from src.ingestion import extract_text

    sig = inspect.signature(extract_text)
    assert sig.parameters["filepath"].annotation is str
    assert sig.return_annotation is str


@pytest.mark.task1
def test_extract_structured_is_annotated_str_to_a_list_of_blocks():
    """list[dict] or a more precise list[TypedDict] both qualify."""
    import typing

    from src.ingestion import extract_structured

    sig = inspect.signature(extract_structured)
    assert sig.parameters["filepath"].annotation is str

    ret = sig.return_annotation
    assert typing.get_origin(ret) is list, f"expected a list annotation, got {ret}"

    (item,) = typing.get_args(ret)
    assert item is dict or typing.is_typeddict(item), (
        f"list item type should be dict or a TypedDict, got {item}"
    )


# ---------------------------------------------------------------------------
# Task 2: extract raw text from a PDF, page by page, concatenated
# ---------------------------------------------------------------------------

PAGE_MARKER = "--- Page {} ---"


@pytest.fixture(scope="module")
def raw_text():
    from src.ingestion import extract_text

    return extract_text(DEMO_PDF)


@pytest.mark.task2
def test_returns_a_string(raw_text):
    assert isinstance(raw_text, str)


@pytest.mark.task2
def test_contains_a_marker_for_every_page(raw_text):
    """demo_prd.pdf has 5 pages; each needs its own marker."""
    missing = [n for n in range(1, 6) if PAGE_MARKER.format(n) not in raw_text]
    assert not missing, f"no marker found for page(s) {missing}"


@pytest.mark.task2
def test_page_markers_appear_in_ascending_order(raw_text):
    positions = [raw_text.index(PAGE_MARKER.format(n)) for n in range(1, 6)]
    assert positions == sorted(positions), f"markers out of order: {positions}"


@pytest.mark.task2
def test_first_page_marker_comes_before_any_body_text(raw_text):
    assert raw_text.index(PAGE_MARKER.format(1)) < raw_text.index(
        "Product Requirements Document"
    )


@pytest.mark.task2
def test_page_content_lands_under_its_own_marker(raw_text):
    """Each page's known first line must sit between its marker and the next."""
    first_lines = {
        1: "Product Requirements Document",
        2: "4. Functional Requirements",
        3: "5. Data Requirements",
        4: "Field Type Description",
        5: "6. Non-Functional Requirements",
    }
    for page, line in first_lines.items():
        start = raw_text.index(PAGE_MARKER.format(page))
        end = (
            raw_text.index(PAGE_MARKER.format(page + 1))
            if page < 5
            else len(raw_text)
        )
        assert line in raw_text[start:end], (
            f"expected {line!r} in the page {page} section"
        )


@pytest.mark.task2
def test_document_order_is_preserved(raw_text):
    assert raw_text.index("2. Goals") < raw_text.index("4. Functional Requirements")
    assert raw_text.index("4. Functional Requirements") < raw_text.index(
        "5. Data Requirements"
    )


@pytest.mark.task2
def test_no_page_text_was_dropped(raw_text):
    """Total page text is 4152 chars; markers only add to that."""
    assert len(raw_text) >= 4152, f"got {len(raw_text)} chars, expected at least 4152"


@pytest.mark.task2
def test_no_literal_none_leaked_into_the_output(raw_text):
    """A page that yields no text must not stringify as 'None'."""
    assert "None" not in raw_text


@pytest.mark.task2
def test_every_marker_sits_alone_on_its_own_line(raw_text):
    """A marker welded to surrounding text is unparseable downstream."""
    lines = raw_text.splitlines()
    for n in range(1, 6):
        marker = PAGE_MARKER.format(n)
        assert marker in lines, (
            f"{marker!r} is not a standalone line; "
            f"found instead: {[ln for ln in lines if marker in ln]}"
        )


@pytest.mark.task2
def test_content_starts_on_the_line_after_its_marker(raw_text):
    lines = raw_text.splitlines()
    first_lines = {
        1: "Product Requirements Document",
        2: "4. Functional Requirements",
        3: "5. Data Requirements",
        4: "Field Type Description",
        5: "6. Non-Functional Requirements",
    }
    for page, expected in first_lines.items():
        i = lines.index(PAGE_MARKER.format(page))
        assert lines[i + 1] == expected, (
            f"line after page {page} marker was {lines[i + 1]!r}, "
            f"expected {expected!r}"
        )


# ---------------------------------------------------------------------------
# Task 3: report pages with no extractable text
# ---------------------------------------------------------------------------
# edge_case_test.pdf: page 1 has text, pages 2 and 3 are empty.


@pytest.mark.task3
def test_empty_pages_do_not_crash():
    from src.ingestion import extract_text

    assert isinstance(extract_text(EDGE_PDF), str)


@pytest.mark.task3
def test_warns_once_per_empty_page(caplog):
    from src.ingestion import extract_text

    with caplog.at_level("WARNING"):
        extract_text(EDGE_PDF)

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 2, (
        f"expected 2 warnings (pages 2 and 3), got {len(warnings)}: "
        f"{[r.getMessage() for r in warnings]}"
    )


@pytest.mark.task3
def test_warning_messages_name_the_skipped_pages(caplog):
    from src.ingestion import extract_text

    with caplog.at_level("WARNING"):
        extract_text(EDGE_PDF)

    messages = " | ".join(r.getMessage() for r in caplog.records)
    assert "2" in messages, f"page 2 not named in warnings: {messages!r}"
    assert "3" in messages, f"page 3 not named in warnings: {messages!r}"


@pytest.mark.task3
def test_does_not_warn_about_pages_that_have_text(caplog):
    from src.ingestion import extract_text

    with caplog.at_level("WARNING"):
        extract_text(EDGE_PDF)

    messages = " | ".join(r.getMessage() for r in caplog.records)
    assert "1" not in messages, f"page 1 has text but was reported: {messages!r}"


@pytest.mark.task3
def test_clean_document_produces_no_warnings(caplog):
    from src.ingestion import extract_text

    with caplog.at_level("WARNING"):
        extract_text(DEMO_PDF)

    assert not caplog.records, (
        f"demo_prd.pdf has text on all 5 pages but warned: "
        f"{[r.getMessage() for r in caplog.records]}"
    )


@pytest.mark.task3
def test_skipped_pages_still_get_their_markers():
    """A skipped page must remain visible in the output, not vanish."""
    from src.ingestion import extract_text

    lines = extract_text(EDGE_PDF).splitlines()
    for n in (1, 2, 3):
        assert PAGE_MARKER.format(n) in lines, f"page {n} marker missing"


@pytest.mark.task3
def test_whitespace_only_page_counts_as_skipped(caplog):
    """Not just None - a page of blanks has no usable text either."""
    from src.ingestion import extract_text

    import src.ingestion as ingestion

    class FakePage:
        def __init__(self, number, text):
            self.page_number = number
            self._text = text

        def extract_text(self):
            return self._text

    class FakePDF:
        pages = [FakePage(1, "real content"), FakePage(2, "   \n  \t ")]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    original = ingestion.pdfplumber.open
    ingestion.pdfplumber.open = lambda _: FakePDF()
    try:
        with caplog.at_level("WARNING"):
            extract_text("fake.pdf")
    finally:
        ingestion.pdfplumber.open = original

    messages = " | ".join(r.getMessage() for r in caplog.records)
    assert "2" in messages, (
        f"whitespace-only page 2 should be reported as skipped, got: {messages!r}"
    )


# ---------------------------------------------------------------------------
# Task 3.5: logging setup lives in the entry point, not the library
# ---------------------------------------------------------------------------


@pytest.mark.task3_5
def test_setup_logging_exists_and_is_callable():
    from src.logger import setup_logging

    assert callable(setup_logging)


@pytest.mark.task3_5
def test_setup_logging_level_defaults_to_info():
    import logging

    from src.logger import setup_logging

    params = inspect.signature(setup_logging).parameters
    assert "level" in params, f"expected a 'level' parameter, got {list(params)}"
    assert params["level"].default == logging.INFO


@pytest.mark.task3_5
def test_importing_the_library_does_not_configure_root_logging():
    """A library must not hijack logging policy just by being imported."""
    import subprocess
    import sys

    probe = (
        "import logging;"
        "import src.ingestion;"
        "print(len(logging.getLogger().handlers))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, cwd="."
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "0", (
        "importing src.ingestion added handlers to the root logger - "
        "basicConfig is still running at import time"
    )


@pytest.mark.task3_5
def test_ingestion_logs_under_its_own_module_name(caplog):
    from src.ingestion import extract_text

    with caplog.at_level("WARNING"):
        extract_text(EDGE_PDF)

    names = {r.name for r in caplog.records}
    assert names == {"src.ingestion"}, (
        f"expected records named 'src.ingestion', got {names}"
    )


# ---------------------------------------------------------------------------
# Task 4a: derive the body-size baseline from the words themselves
# ---------------------------------------------------------------------------


def _w(size, text="x", fontname="Helvetica"):
    """Build a minimal pdfplumber-shaped word dict."""
    return {"text": text, "size": size, "fontname": fontname}


@pytest.mark.task4a
def test_body_baseline_exists_and_is_callable():
    from src.ingestion import _body_baseline

    assert callable(_body_baseline)


@pytest.mark.task4a
def test_body_baseline_returns_the_most_common_size():
    from src.ingestion import _body_baseline

    words = [_w(10.0), _w(10.0), _w(10.0), _w(18.0), _w(14.0)]
    assert _body_baseline(words) == 10.0


@pytest.mark.task4a
def test_body_baseline_is_not_the_largest_or_smallest_size():
    """Baseline is the most FREQUENT size, not min or max."""
    from src.ingestion import _body_baseline

    words = [_w(8.0), _w(30.0), _w(12.5), _w(12.5), _w(12.5), _w(44.0)]
    assert _body_baseline(words) == 12.5


@pytest.mark.task4a
def test_body_baseline_returns_a_float():
    from src.ingestion import _body_baseline

    assert isinstance(_body_baseline([_w(10.0), _w(10.0)]), float)


@pytest.mark.task4a
def test_body_baseline_rounds_away_float_noise():
    """9.9999 and 10.0001 are the same logical size and must not split."""
    from src.ingestion import _body_baseline

    words = [_w(9.99999), _w(10.00001), _w(10.0), _w(18.0), _w(18.0)]
    assert _body_baseline(words) == 10.0


@pytest.mark.task4a
def test_body_baseline_result_is_already_rounded():
    from src.ingestion import _body_baseline

    words = [_w(11.123456), _w(11.123457), _w(20.0)]
    assert _body_baseline(words) == 11.1


@pytest.mark.task4a
def test_body_baseline_handles_a_single_word():
    from src.ingestion import _body_baseline

    assert _body_baseline([_w(13.0)]) == 13.0


@pytest.mark.task4a
def test_body_baseline_raises_on_empty_input():
    from src.ingestion import _body_baseline

    with pytest.raises(ValueError):
        _body_baseline([])


@pytest.mark.task4a
def test_body_baseline_of_the_demo_pdf_is_ten_points():
    """Ground truth: demo_prd.pdf body text is 10.0pt Helvetica."""
    import pdfplumber

    from src.ingestion import _body_baseline

    words = []
    with pdfplumber.open(DEMO_PDF) as pdf:
        for page in pdf.pages:
            words.extend(page.extract_words(extra_attrs=["size", "fontname"]))

    assert _body_baseline(words) == 10.0


# ---------------------------------------------------------------------------
# Task 4b: classify one word as heading or body
# ---------------------------------------------------------------------------


@pytest.mark.task4b
def test_is_heading_exists_and_is_callable():
    from src.ingestion import _is_heading

    assert callable(_is_heading)


@pytest.mark.task4b
def test_word_larger_than_baseline_is_a_heading():
    from src.ingestion import _is_heading

    assert _is_heading(_w(18.0), 10.0) is True


@pytest.mark.task4b
def test_word_at_the_baseline_is_body():
    from src.ingestion import _is_heading

    assert _is_heading(_w(10.0), 10.0) is False


@pytest.mark.task4b
def test_word_smaller_than_baseline_is_body():
    from src.ingestion import _is_heading

    assert _is_heading(_w(8.0), 10.0) is False


@pytest.mark.task4b
def test_bold_word_at_baseline_size_is_still_a_heading():
    from src.ingestion import _is_heading

    assert _is_heading(_w(10.0, fontname="Helvetica-Bold"), 10.0) is True


@pytest.mark.task4b
def test_bold_detection_handles_subset_prefixed_font_names():
    """Embedded fonts arrive prefixed, e.g. 'ABCDEF+Arial-BoldMT'."""
    from src.ingestion import _is_heading

    assert _is_heading(_w(10.0, fontname="ABCDEF+Arial-BoldMT"), 10.0) is True
    assert _is_heading(
        _w(10.0, fontname="TimesNewRomanPS-BoldItalicMT"), 10.0
    ) is True


@pytest.mark.task4b
def test_bold_detection_is_case_insensitive():
    from src.ingestion import _is_heading

    assert _is_heading(_w(10.0, fontname="Arial-bold"), 10.0) is True
    assert _is_heading(_w(10.0, fontname="Roboto-SEMIBOLD"), 10.0) is True


@pytest.mark.task4b
def test_regular_font_name_is_not_mistaken_for_bold():
    from src.ingestion import _is_heading

    assert _is_heading(_w(10.0, fontname="Helvetica"), 10.0) is False
    assert _is_heading(_w(10.0, fontname="ABCDEF+Arial-Regular"), 10.0) is False
    assert _is_heading(_w(10.0, fontname="Times-Italic"), 10.0) is False


@pytest.mark.task4b
def test_size_comparison_ignores_float_noise():
    """10.00001 against a 10.0 baseline is the same size, not larger."""
    from src.ingestion import _is_heading

    assert _is_heading(_w(10.00001), 10.0) is False
    assert _is_heading(_w(9.99999), 10.0) is False


@pytest.mark.task4b
def test_returns_an_actual_bool():
    from src.ingestion import _is_heading

    assert isinstance(_is_heading(_w(18.0), 10.0), bool)


@pytest.mark.task4b
def test_works_against_a_non_standard_baseline():
    """Nothing may assume 10-12pt; a 30pt-body document must work too."""
    from src.ingestion import _is_heading

    assert _is_heading(_w(44.0), 30.0) is True
    assert _is_heading(_w(30.0), 30.0) is False
    assert _is_heading(_w(12.0), 30.0) is False


# ---------------------------------------------------------------------------
# Task 4c: merge consecutive same-type words into blocks
# ---------------------------------------------------------------------------


def _words(*specs, size=10.0):
    """_words(('Big', 18.0), ('small', 10.0)) -> word dicts in order."""
    out = []
    for spec in specs:
        if isinstance(spec, tuple):
            text, sz = spec
            out.append(_w(sz, text=text))
        else:
            out.append(_w(size, text=spec))
    return out


@pytest.mark.task4c
def test_group_words_exists_and_is_callable():
    from src.ingestion import _group_words

    assert callable(_group_words)


@pytest.mark.task4c
def test_empty_word_list_yields_no_blocks():
    from src.ingestion import _group_words

    assert _group_words([], 10.0, 1) == []


@pytest.mark.task4c
def test_single_body_word_becomes_one_block():
    from src.ingestion import _group_words

    assert _group_words(_words("hello"), 10.0, 3) == [
        {"text": "hello", "type": "body", "page": 3}
    ]


@pytest.mark.task4c
def test_consecutive_same_type_words_merge_into_one_block():
    from src.ingestion import _group_words

    words = _words("the", "quick", "brown", "fox")
    assert _group_words(words, 10.0, 1) == [
        {"text": "the quick brown fox", "type": "body", "page": 1}
    ]


@pytest.mark.task4c
def test_heading_run_merges_into_one_heading_block():
    from src.ingestion import _group_words

    words = _words(("4.1", 14.0), ("Notification", 14.0), ("Sending", 14.0))
    assert _group_words(words, 10.0, 2) == [
        {"text": "4.1 Notification Sending", "type": "heading", "page": 2}
    ]


@pytest.mark.task4c
def test_first_block_is_not_dropped_on_a_type_change():
    """Classic bug: initializing current_type to a guess eats block one."""
    from src.ingestion import _group_words

    words = _words(("Title", 18.0), ("body", 10.0), ("text", 10.0))
    assert _group_words(words, 10.0, 1) == [
        {"text": "Title", "type": "heading", "page": 1},
        {"text": "body text", "type": "body", "page": 1},
    ]


@pytest.mark.task4c
def test_final_block_is_flushed_after_the_loop():
    """Classic bug: the trailing run never gets emitted."""
    from src.ingestion import _group_words

    words = _words(("intro", 10.0), ("7.", 18.0), ("Out", 18.0), ("of", 18.0))
    result = _group_words(words, 10.0, 5)
    assert len(result) == 2, f"trailing heading block was dropped: {result}"
    assert result[-1] == {"text": "7. Out of", "type": "heading", "page": 5}


@pytest.mark.task4c
def test_alternating_types_produce_one_block_each():
    from src.ingestion import _group_words

    words = _words(("A", 18.0), ("b", 10.0), ("C", 18.0), ("d", 10.0))
    assert _group_words(words, 10.0, 1) == [
        {"text": "A", "type": "heading", "page": 1},
        {"text": "b", "type": "body", "page": 1},
        {"text": "C", "type": "heading", "page": 1},
        {"text": "d", "type": "body", "page": 1},
    ]


@pytest.mark.task4c
def test_blocks_are_returned_in_reading_order():
    from src.ingestion import _group_words

    words = _words(("H1", 18.0), ("one", 10.0), ("H2", 18.0), ("two", 10.0))
    texts = [b["text"] for b in _group_words(words, 10.0, 1)]
    assert texts == ["H1", "one", "H2", "two"]


@pytest.mark.task4c
def test_every_block_carries_the_page_it_was_given():
    from src.ingestion import _group_words

    words = _words(("A", 18.0), ("b", 10.0), ("C", 18.0))
    assert all(b["page"] == 7 for b in _group_words(words, 10.0, 7))


@pytest.mark.task4c
def test_bold_run_at_body_size_still_forms_a_heading_block():
    from src.ingestion import _group_words

    words = [
        _w(10.0, text="Field", fontname="Helvetica-Bold"),
        _w(10.0, text="Type", fontname="Helvetica-Bold"),
        _w(10.0, text="description", fontname="Helvetica"),
    ]
    assert _group_words(words, 10.0, 4) == [
        {"text": "Field Type", "type": "heading", "page": 4},
        {"text": "description", "type": "body", "page": 4},
    ]


@pytest.mark.task4c
def test_whitespace_only_words_do_not_create_empty_blocks():
    from src.ingestion import _group_words

    words = _words("  ", " ")
    assert _group_words(words, 10.0, 1) == []


@pytest.mark.task4c
def test_block_text_has_no_stray_edge_whitespace():
    from src.ingestion import _group_words

    words = [_w(10.0, text=" padded "), _w(10.0, text="word")]
    (block,) = _group_words(words, 10.0, 1)
    assert block["text"] == block["text"].strip()


def _positioned(text, size, top, fontname="Helvetica-Bold"):
    """A word with vertical position, as pdfplumber returns it."""
    return {"text": text, "size": size, "fontname": fontname, "top": top, "bottom": top + size}


@pytest.mark.task4c
def test_same_size_headings_far_apart_split_into_two_blocks():
    """Two 14pt headings stacked with a big gap are separate headings."""
    from src.ingestion import _group_words

    words = [
        _positioned("4.1", 14.0, 100.0),
        _positioned("Sending", 14.0, 100.0),
        _positioned("4.2", 14.0, 130.0),  # gap = 130 - 114 = 16 > 0.5 * 14
        _positioned("Templates", 14.0, 130.0),
    ]
    assert [b["text"] for b in _group_words(words, 10.0, 1)] == ["4.1 Sending", "4.2 Templates"]


@pytest.mark.task4c
def test_wrapped_heading_stays_one_block():
    """A long heading wrapping onto a tightly spaced next line is one heading."""
    from src.ingestion import _group_words

    words = [
        _positioned("6.", 18.0, 60.0),
        _positioned("Non-Functional", 18.0, 60.0),
        _positioned("Requirements", 18.0, 82.0),  # gap = 82 - 78 = 4 < 0.5 * 18
    ]
    assert _group_words(words, 10.0, 1) == [
        {"text": "6. Non-Functional Requirements", "type": "heading", "page": 1}
    ]


@pytest.mark.task4c
def test_body_paragraph_is_not_split_on_line_gaps():
    """The gap rule applies only to headings; paragraphs stay whole."""
    from src.ingestion import _group_words

    words = [
        _positioned("first", 10.0, 100.0, fontname="Helvetica"),
        _positioned("second", 10.0, 140.0, fontname="Helvetica"),  # large gap
    ]
    assert _group_words(words, 10.0, 1) == [
        {"text": "first second", "type": "body", "page": 1}
    ]


# ---------------------------------------------------------------------------
# Task 4: heading vs. body detection
# ---------------------------------------------------------------------------
# demo_prd.pdf body baseline is 10.0pt Helvetica; headings are 14pt/18pt bold.


@pytest.fixture(scope="module")
def blocks():
    from src.ingestion import extract_structured

    return extract_structured(DEMO_PDF)


@pytest.mark.task4
def test_returns_a_non_trivial_list_of_blocks(blocks):
    assert isinstance(blocks, list)
    assert len(blocks) > 10, (
        f"got {len(blocks)} blocks; a 5-page document with ~15 headings "
        f"should produce far more - blocks are probably being merged or dropped"
    )


@pytest.mark.task4
def test_every_block_has_the_required_shape(blocks):
    # Task 6 added "table" blocks, which also carry their structured "rows".
    # Epic 2 Task 1 added "level" to headings (for heading paths).
    # Epic 4 retrieval fix added "list_item" to bullet-item body blocks.
    extra = {"table": {"rows"}, "heading": {"level"}, "body": set()}
    for i, b in enumerate(blocks):
        expected_keys = {"text", "type", "page"} | extra.get(b["type"], set())
        if b.get("list_item"):
            assert b["type"] == "body" and b["list_item"] is True
            expected_keys = expected_keys | {"list_item"}
        assert set(b) == expected_keys, f"block {i} has keys {set(b)}"
        assert isinstance(b["text"], str), f"block {i} text is {type(b['text'])}"
        assert b["type"] in ("heading", "body", "table"), f"block {i} type is {b['type']!r}"
        assert isinstance(b["page"], int), f"block {i} page is {type(b['page'])}"


@pytest.mark.task4
def test_no_block_is_empty_or_untrimmed(blocks):
    for i, b in enumerate(blocks):
        assert b["text"].strip(), f"block {i} is empty or whitespace-only"
        assert b["text"] == b["text"].strip(), f"block {i} has stray edge whitespace"


@pytest.mark.task4
def test_first_block_is_the_document_title(blocks):
    assert blocks[0] == {
        "text": "Product Requirements Document",
        "type": "heading",
        "page": 1,
        "level": 1,
    }


@pytest.mark.task4
def test_all_five_pages_are_represented(blocks):
    assert sorted({b["page"] for b in blocks}) == [1, 2, 3, 4, 5]


@pytest.mark.task4
def test_no_block_spans_a_page_boundary(blocks):
    """Page numbers must be non-decreasing across the block list."""
    pages = [b["page"] for b in blocks]
    assert pages == sorted(pages), f"blocks out of page order: {pages}"


@pytest.mark.task4
def test_known_headings_are_detected_as_separate_blocks(blocks):
    headings = [b["text"] for b in blocks if b["type"] == "heading"]
    for expected in (
        "1. Overview",
        "2. Goals",
        "3. User Roles",
        "4. Functional Requirements",
        "4.1 Notification Sending",
        "5. Data Requirements",
        "5.1 User",
        "6. Non-Functional Requirements",
        "7. Out of Scope",
    ):
        assert expected in headings, (
            f"{expected!r} not found as a standalone heading. Got: {headings}"
        )


@pytest.mark.task4
def test_body_text_is_not_misclassified_as_heading(blocks):
    headings = " ".join(b["text"] for b in blocks if b["type"] == "heading")
    assert "centralized notification service" not in headings
    assert "exponential backoff" not in headings


@pytest.mark.task4
def test_overview_paragraph_follows_its_heading_as_body(blocks):
    texts = [b["text"] for b in blocks]
    i = texts.index("1. Overview")
    nxt = blocks[i + 1]
    assert nxt["type"] == "body", f"block after '1. Overview' is {nxt['type']}"
    assert nxt["text"].startswith("NotifyHub is a centralized notification service"), (
        f"got: {nxt['text'][:80]!r}"
    )


@pytest.mark.task4
def test_headings_and_body_both_present_in_meaningful_amounts(blocks):
    kinds = Counter(b["type"] for b in blocks)
    assert kinds["heading"] >= 9, f"only {kinds['heading']} headings found"
    assert kinds["body"] >= 9, f"only {kinds['body']} body blocks found"


@pytest.mark.task4
def test_baseline_is_derived_not_hardcoded():
    """A document whose body text is 30pt must still classify correctly."""
    import src.ingestion as ingestion
    from src.ingestion import extract_structured

    def word(text, size, bold=False):
        return {
            "text": text,
            "size": size,
            "fontname": "Helvetica-Bold" if bold else "Helvetica",
        }

    class FakePage:
        page_number = 1
        height = 792.0

        def extract_words(self, **kwargs):
            return [
                word("BIG", 44.0, bold=True),
                word("this", 30.0),
                word("is", 30.0),
                word("body", 30.0),
                word("text", 30.0),
            ]

        def find_tables(self):  # Task 6: extract_structured now looks for tables
            return []

    class FakePDF:
        pages = [FakePage()]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    original = ingestion.pdfplumber.open
    ingestion.pdfplumber.open = lambda _: FakePDF()
    try:
        result = extract_structured("fake.pdf")
    finally:
        ingestion.pdfplumber.open = original

    assert result == [
        {"text": "BIG", "type": "heading", "page": 1, "level": 1},
        {"text": "this is body text", "type": "body", "page": 1},
    ], f"got {result}"


# ---------------------------------------------------------------------------
# Task 5: table extraction
# ---------------------------------------------------------------------------
# demo_prd.pdf has 5 ruled tables: role permissions (p1), User,
# NotificationPreference, Template (p3), NotificationLog (p4).


@pytest.mark.task5
def test_clean_cell_turns_none_into_empty_string():
    from src.ingestion import _clean_cell

    assert _clean_cell(None) == ""


@pytest.mark.task5
def test_clean_cell_joins_wrapped_lines_and_trims():
    from src.ingestion import _clean_cell

    assert _clean_cell("  Email subject\nline  (nullable) ") == "Email subject line (nullable)"


@pytest.mark.task5
def test_page_tables_drops_empty_rows_and_empty_tables():
    from src.ingestion import _page_tables

    class FakeTable:
        def __init__(self, rows):
            self._rows = rows
            self.bbox = (1.04, 2.0, 3.0, 4.0)

        def extract(self):
            return self._rows

    class FakePage:
        page_number = 2

        def find_tables(self):
            return [
                FakeTable([["A", "B"], [None, None], ["1", None]]),
                FakeTable([[None, ""]]),  # nothing in it -> skipped
            ]

    assert _page_tables(FakePage()) == [
        {"rows": [["A", "B"], ["1", ""]], "page": 2, "bbox": (1.0, 2.0, 3.0, 4.0)}
    ]


@pytest.fixture(scope="module")
def tables():
    from src.ingestion import extract_tables

    return extract_tables(DEMO_PDF)


@pytest.mark.task5
def test_finds_all_five_demo_tables_on_the_right_pages(tables):
    assert [t["page"] for t in tables] == [1, 3, 3, 3, 4]


@pytest.mark.task5
def test_every_table_has_the_required_shape(tables):
    for i, t in enumerate(tables):
        assert set(t) == {"rows", "page", "bbox"}, f"table {i} has keys {set(t)}"
        assert len(t["bbox"]) == 4
        assert all(isinstance(c, str) for row in t["rows"] for c in row)


@pytest.mark.task5
def test_rows_are_rectangular(tables):
    """Every row has the same number of columns as the header."""
    for i, t in enumerate(tables):
        widths = {len(row) for row in t["rows"]}
        assert len(widths) == 1, f"table {i} has ragged rows: {widths}"


@pytest.mark.task5
def test_role_permissions_table_is_intact(tables):
    assert tables[0]["rows"] == [
        ["Role", "Manage Templates", "Send Notifications", "View Delivery Logs", "Manage Own Preferences"],
        ["Admin", "Yes", "Yes", "Yes", "Yes"],
        ["Developer", "No", "Yes", "Yes", "Yes"],
        ["End User", "No", "No", "No", "Yes"],
    ]


@pytest.mark.task5
def test_data_tables_share_the_field_type_description_header(tables):
    for t in tables[1:]:
        assert t["rows"][0] == ["Field", "Type", "Description"]


@pytest.mark.task5
def test_cell_containing_commas_stays_one_cell(tables):
    """Enum lists with commas must not be split across columns."""
    log = tables[4]
    status = next(row for row in log["rows"] if row[0] == "status")
    assert status == ["status", "Enum(queued, sent, delivered, failed, skipped)", "Current delivery status"]


@pytest.mark.task5
def test_table_bbox_sits_below_its_section_heading(tables):
    """User table (p3) starts below '5.1 User' heading at top=134.9."""
    x0, top, x1, bottom = tables[1]["bbox"]
    assert x0 < x1 and top < bottom
    assert top > 134.9


@pytest.mark.task5
def test_pdf_without_tables_returns_empty_list():
    from src.ingestion import extract_tables

    assert extract_tables(EDGE_PDF) == []


# ---------------------------------------------------------------------------
# Task 6: one ordered, typed block structure (headings + body + tables)
# ---------------------------------------------------------------------------


@pytest.mark.task6
def test_table_to_markdown_renders_header_separator_and_rows():
    from src.ingestion import table_to_markdown

    assert table_to_markdown([["Field", "Type"], ["id", "UUID"]]) == (
        "| Field | Type |\n"
        "| --- | --- |\n"
        "| id | UUID |"
    )


@pytest.mark.task6
def test_table_to_markdown_escapes_pipes_inside_cells():
    from src.ingestion import table_to_markdown

    md = table_to_markdown([["Expr"], ["a|b"]])
    assert md.splitlines()[-1] == "| a\\|b |"


@pytest.mark.task6
def test_inside_uses_the_word_centre():
    from src.ingestion import _inside

    bbox = (100.0, 100.0, 200.0, 200.0)
    word = {"text": "x", "size": 10.0, "fontname": "H", "x0": 150.0, "x1": 160.0}
    assert _inside({**word, "top": 150.0, "bottom": 160.0}, bbox)
    # Bottom edge pokes 2pt into the table, but the centre is outside it.
    assert not _inside({**word, "top": 92.0, "bottom": 102.0}, bbox)


@pytest.mark.task6
def test_interleave_places_table_between_text_above_and_below():
    from src.ingestion import _interleave

    def w(text, top):
        return {"text": text, "size": 10.0, "fontname": "Helvetica", "top": top, "bottom": top + 10}

    table = {"rows": [["H"], ["v"]], "page": 1, "bbox": (0.0, 50.0, 100.0, 80.0)}
    blocks = _interleave([w("before", 10.0), w("after", 90.0)], [table], 10.0, 1)
    assert [(b["type"], b["text"]) for b in blocks] == [
        ("body", "before"),
        ("table", "| H |\n| --- |\n| v |"),
        ("body", "after"),
    ]


@pytest.mark.task6
def test_demo_has_five_table_blocks_with_rows(blocks):
    tables = [b for b in blocks if b["type"] == "table"]
    assert len(tables) == 5
    assert all(b["rows"] and b["text"].startswith("| ") for b in tables)


@pytest.mark.task6
def test_table_header_words_no_longer_leak_in_as_headings(blocks):
    """Before Task 6, bold 'Field Type Description' header cells became headings."""
    text_blocks = [b["text"] for b in blocks if b["type"] != "table"]
    assert not any("Field Type Description" in t for t in text_blocks)
    assert not any("Unique identifier" in t for t in text_blocks)


@pytest.mark.task6
def test_each_data_table_directly_follows_its_section_heading(blocks):
    texts = [b["text"] for b in blocks]
    for heading in ("5.1 User", "5.2 NotificationPreference", "5.3 Template"):
        nxt = blocks[texts.index(heading) + 1]
        assert nxt["type"] == "table", f"block after {heading!r} is {nxt['type']}"
        assert nxt["rows"][0] == ["Field", "Type", "Description"]


@pytest.mark.task6
def test_role_table_sits_between_its_heading_and_section_4(blocks):
    texts = [b["text"] for b in blocks]
    role_table = next(i for i, b in enumerate(blocks) if b["type"] == "table")
    assert texts.index("3.1 Role Permissions") < role_table < texts.index("4. Functional Requirements")


@pytest.mark.task6
def test_table_only_document_skips_the_baseline():
    """No body words at all must not crash _body_baseline."""
    import src.ingestion as ingestion
    from src.ingestion import extract_structured

    class FakeTable:
        bbox = (0.0, 0.0, 100.0, 100.0)

        def extract(self):
            return [["A"], ["1"]]

    class FakePage:
        page_number = 1
        height = 792.0

        def extract_words(self, **kwargs):
            return []

        def find_tables(self):
            return [FakeTable()]

    class FakePDF:
        pages = [FakePage()]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    original = ingestion.pdfplumber.open
    ingestion.pdfplumber.open = lambda _: FakePDF()
    try:
        result = extract_structured("fake.pdf")
    finally:
        ingestion.pdfplumber.open = original

    assert [b["type"] for b in result] == ["table"]


# ---------------------------------------------------------------------------
# Task 7: clean PDF extraction artifacts
# ---------------------------------------------------------------------------


def _pw(text, top, size=10.0, fontname="Helvetica"):
    """Positioned word, shaped like pdfplumber output."""
    return {"text": text, "size": size, "fontname": fontname, "top": top, "bottom": top + size}


@pytest.mark.task7
def test_strip_cid_removes_placeholders_and_tidies_spaces():
    from src.ingestion import _strip_cid

    assert _strip_cid("(cid:127)") == ""
    assert _strip_cid("a(cid:3)b") == "a b"
    assert _strip_cid("(cid:127) Provide  a single API") == "Provide a single API"


@pytest.mark.task7
def test_strip_cid_words_drops_glyph_only_words_and_keeps_the_rest():
    from src.ingestion import _strip_cid_words

    words = [_pw("(cid:127)", 10, size=12.0), _pw("Provide", 10), _pw("x(cid:9)", 10)]
    assert [w["text"] for w in _strip_cid_words(words)] == ["Provide", "x"]


@pytest.mark.task7
def test_strip_cid_words_keeps_position_and_font_attributes():
    from src.ingestion import _strip_cid_words

    (w,) = _strip_cid_words([_pw("x(cid:9)", 42.0, size=14.0, fontname="Helvetica-Bold")])
    assert (w["top"], w["size"], w["fontname"]) == (42.0, 14.0, "Helvetica-Bold")


def _pages(*page_word_lists, height=792.0):
    return [{"page": i + 1, "height": height, "words": ws} for i, ws in enumerate(page_word_lists)]


@pytest.mark.task7
def test_repeated_header_and_numbered_footer_are_removed():
    from src.ingestion import _remove_repeated_margins

    pages = _pages(*[
        [_pw("NotifyHub", 20), _pw("PRD", 20), _pw("content", 300),
         _pw("Page", 760), _pw(str(n), 760)]
        for n in (1, 2, 3)
    ])
    _remove_repeated_margins(pages)
    assert all([w["text"] for w in p["words"]] == ["content"] for p in pages)


@pytest.mark.task7
def test_margin_line_on_only_one_page_is_kept():
    """A heading near the top of a single page must not be mistaken for a header."""
    from src.ingestion import _remove_repeated_margins

    pages = _pages([_pw("Intro", 20)], [_pw("body", 300)], [_pw("body", 300)])
    _remove_repeated_margins(pages)
    assert [w["text"] for w in pages[0]["words"]] == ["Intro"]


@pytest.mark.task7
def test_repeated_text_outside_the_margins_is_kept():
    """Repetition alone isn't enough: it must also sit in a margin zone."""
    from src.ingestion import _remove_repeated_margins

    pages = _pages(*[[_pw("Field", 300)] for _ in range(3)])
    _remove_repeated_margins(pages)
    assert all(len(p["words"]) == 1 for p in pages)


@pytest.mark.task7
def test_single_page_document_never_loses_margin_text():
    from src.ingestion import _remove_repeated_margins

    pages = _pages([_pw("Title", 20), _pw("Page", 760), _pw("1", 760)])
    _remove_repeated_margins(pages)
    assert len(pages[0]["words"]) == 3


@pytest.mark.task7
def test_line_break_hyphenation_is_rejoined():
    from src.ingestion import _join_hyphenated

    words = [_pw("the", 100), _pw("notifi-", 100), _pw("cation", 114), _pw("is", 114)]
    assert [w["text"] for w in _join_hyphenated(words)] == ["the", "notification", "is"]


@pytest.mark.task7
def test_hyphen_mid_line_is_not_joined():
    """'opt-' followed by a word on the SAME line isn't a line-break split."""
    from src.ingestion import _join_hyphenated

    words = [_pw("opt-", 100), _pw("in", 100)]
    assert [w["text"] for w in _join_hyphenated(words)] == ["opt-", "in"]


@pytest.mark.task7
def test_hyphen_before_capitalised_word_or_lone_dash_is_not_joined():
    from src.ingestion import _join_hyphenated

    capital = [_pw("API-", 100), _pw("Gateway", 114)]
    dash = [_pw("-", 100), _pw("next", 114)]
    assert [w["text"] for w in _join_hyphenated(capital)] == ["API-", "Gateway"]
    assert [w["text"] for w in _join_hyphenated(dash)] == ["-", "next"]


@pytest.mark.task7
def test_no_cid_placeholders_survive_in_demo_blocks(blocks):
    assert not any("(cid:" in b["text"] for b in blocks)


@pytest.mark.task7
def test_goals_bullets_become_one_list_item_block_each(blocks):
    """Originally the bullets merged into one paragraph; the Epic 4 retrieval
    test showed merged bullets dilute each other, so each is now its own block."""
    texts = [b["text"] for b in blocks]
    start = texts.index("2. Goals") + 1
    goals = blocks[start:start + 4]
    assert [b["text"] for b in goals] == [
        "Provide a single API for sending notifications across channels.",
        "Allow users to manage their notification preferences per channel.",
        "Track delivery status and provide retry on failure.",
        "Support templated messages with variable substitution.",
    ]
    assert all(b["type"] == "body" and b.get("list_item") for b in goals)
    assert blocks[start + 4]["text"] == "3. User Roles"


@pytest.mark.task7
def test_demo_list_items_are_exactly_the_eight_bullets(blocks):
    items = [b for b in blocks if b.get("list_item")]
    assert len(items) == 8  # 4 Goals + 4 Non-Functional Requirements
    assert not any(b.get("list_item") for b in blocks if b["text"].startswith("NotifyHub is"))


@pytest.mark.task7
def test_demo_headings_are_all_real_section_headings(blocks):
    headings = [b["text"] for b in blocks if b["type"] == "heading"]
    assert len(headings) == 18, headings


# ---------------------------------------------------------------------------
# Task 9: gap coverage - empty pages, mixed documents, cleanup wiring
# ---------------------------------------------------------------------------
# Helpers (word, FakePage, FakeTable, fake_pdf) live in tests/conftest.py.

from tests.conftest import FakePage, FakeTable, word  # noqa: E402


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]


@pytest.mark.task9
def test_structured_warns_about_each_empty_page_of_the_edge_pdf(caplog):
    from src.ingestion import extract_structured

    blocks = extract_structured(EDGE_PDF)
    assert [(b["type"], b["page"]) for b in blocks] == [("body", 1)]
    msgs = _warnings(caplog)
    assert any("page 2" in m for m in msgs) and any("page 3" in m for m in msgs)
    assert not any("page 1" in m for m in msgs)


@pytest.mark.task9
def test_structured_demo_pdf_logs_no_warnings(caplog):
    from src.ingestion import extract_structured

    extract_structured(DEMO_PDF)
    assert _warnings(caplog) == []


@pytest.mark.task9
def test_table_only_page_is_not_reported_as_empty(fake_pdf, caplog):
    from src.ingestion import extract_structured

    fake_pdf([
        FakePage(1, words=[word("intro", 100)]),
        FakePage(2, tables=[FakeTable([["A"], ["1"]], (60.0, 60.0, 300.0, 200.0))]),
    ])
    extract_structured("fake.pdf")
    assert _warnings(caplog) == []


@pytest.mark.task9
def test_fully_empty_document_returns_nothing_and_suggests_ocr(fake_pdf, caplog):
    from src.ingestion import extract_structured

    fake_pdf([FakePage(1), FakePage(2)])
    assert extract_structured("scan.pdf") == []
    msgs = _warnings(caplog)
    assert sum("No extractable text on page" in m for m in msgs) == 2
    assert any("scanned" in m and "scan.pdf" in m for m in msgs)


@pytest.mark.task9
def test_mixed_document_text_table_empty_page_text(fake_pdf, caplog):
    """Text + table on p1, blank p2, text on p3: order, pages and warnings all right."""
    from src.ingestion import extract_structured

    fake_pdf([
        FakePage(1, words=[
            word("Data", 60, size=14, bold=True),
            word("fields", 90), word("below", 90, x0=110),
            word("id", 120),                       # inside the table -> excluded
            word("after", 300), word("table", 300, x0=110),
        ], tables=[FakeTable([["Field"], ["id"]], (60.0, 115.0, 300.0, 200.0))]),
        FakePage(2),
        FakePage(3, words=[word("closing", 100), word("text", 100, x0=120)]),
    ])
    blocks = extract_structured("fake.pdf")
    assert [(b["page"], b["type"], b["text"].splitlines()[0]) for b in blocks] == [
        (1, "heading", "Data"),
        (1, "body", "fields below"),
        (1, "table", "| Field |"),
        (1, "body", "after table"),
        (3, "body", "closing text"),
    ]
    assert [m for m in _warnings(caplog) if "page" in m] == ["No extractable text on page 2"]


@pytest.mark.task9
def test_cleanup_steps_are_wired_into_extract_structured(fake_pdf):
    """Unit tests cover each cleanup alone; this checks extract_structured runs them."""
    from src.ingestion import extract_structured

    def page(n, body):
        return FakePage(n, words=[
            word("(cid:127)", 100, size=12),       # bullet glyph
            *body,
            word("Page", 770), word(str(n), 770, x0=100),  # running footer
        ])

    fake_pdf([
        page(1, [word("notifi-", 100, x0=90), word("cation", 114), word("works", 114, x0=110)]),
        page(2, [word("second", 100, x0=90)]),
        page(3, [word("third", 100, x0=90)]),
    ])
    text = " ".join(b["text"] for b in extract_structured("fake.pdf"))
    assert text == "notification works second third"


@pytest.mark.task9
def test_main_prints_blocks_and_summary(tmp_path, monkeypatch, capsys):
    import main
    from src.cache import load_or_extract

    monkeypatch.setattr(main, "load_or_extract", lambda p: load_or_extract(p, tmp_path))
    monkeypatch.setattr("sys.argv", ["main.py", DEMO_PDF])
    main.main()
    out = capsys.readouterr().out
    assert "p1   heading  1. Overview" in out
    assert out.rstrip().endswith("39 blocks: 16 body, 18 heading, 5 table")


@pytest.mark.task9
def test_main_chunks_flag_prints_section_chunks(tmp_path, monkeypatch, capsys):
    import main
    from src.cache import load_or_extract

    monkeypatch.setattr(main, "load_or_extract", lambda p: load_or_extract(p, tmp_path))
    monkeypatch.setattr("sys.argv", ["main.py", DEMO_PDF, "--chunks"])
    main.main()
    out = capsys.readouterr().out
    assert "5. Data Requirements > 5.3 Template" in out
    assert out.rstrip().endswith("22 chunks, 39-450 chars (avg 185)")


@pytest.mark.task9
def test_main_rejects_bad_overlap_as_usage_error(tmp_path, monkeypatch, capsys):
    import main
    from src.cache import load_or_extract

    monkeypatch.setattr(main, "load_or_extract", lambda p: load_or_extract(p, tmp_path))
    monkeypatch.setattr("sys.argv", ["main.py", DEMO_PDF, "--chunks", "--chunk-size", "100", "--overlap", "200"])
    with pytest.raises(SystemExit) as exc:
        main.main()
    assert exc.value.code == 2  # argparse usage error, not a traceback
    assert "overlap must be in" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Epic 4 retrieval fix: bullet items as separate blocks
# ---------------------------------------------------------------------------


def _body_word(text, top, x0):
    return word(text, top, x0=x0)  # 10pt Helvetica body word from conftest


@pytest.mark.task7
@pytest.mark.parametrize("glyph", ["(cid:127)", "•", "●", "▪"])
def test_bullet_glyph_flags_the_next_word_as_list_start(glyph):
    from src.ingestion import _strip_cid_words

    out = _strip_cid_words([word(glyph, 100, x0=60), word("Provide", 100, x0=78), word("API", 100, x0=120)])
    assert [w["text"] for w in out] == ["Provide", "API"]
    assert out[0].get("list_start") is True and "list_start" not in out[1]


@pytest.mark.task7
@pytest.mark.parametrize("dash", ["-", "–", "—", "*"])
def test_dashes_are_not_treated_as_bullets(dash):
    from src.ingestion import _strip_cid_words

    out = _strip_cid_words([word("email", 100), word(dash, 100, x0=110), word("SMS", 100, x0=120)])
    assert [w["text"] for w in out] == ["email", dash, "SMS"]
    assert not any(w.get("list_start") for w in out)


@pytest.mark.task7
def test_hyphen_join_keeps_list_start():
    from src.ingestion import _join_hyphenated

    first = {**word("notifi-", 100, x0=78), "list_start": True}
    (joined,) = _join_hyphenated([first, word("cation", 114, x0=78)])
    assert joined["text"] == "notification" and joined.get("list_start") is True


def _list_words():
    """Two bullet items (one wrapping onto a 2nd line), then a normal paragraph."""
    from src.ingestion import _strip_cid_words

    return _strip_cid_words([
        word("•", 100, x0=60), _body_word("First", 100, 78), _body_word("item", 100, 110),
        _body_word("wraps", 114, 78),                      # same indent: still item 1
        word("•", 136, x0=60), _body_word("Second", 136, 78),
        _body_word("Paragraph", 160, 60), _body_word("resumes", 160, 120),  # back at margin
    ])


@pytest.mark.task7
def test_group_words_makes_one_block_per_bullet_and_ends_list_at_margin():
    from src.ingestion import _group_words

    assert _group_words(_list_words(), 10.0, 1) == [
        {"text": "First item wraps", "type": "body", "page": 1, "list_item": True},
        {"text": "Second", "type": "body", "page": 1, "list_item": True},
        {"text": "Paragraph resumes", "type": "body", "page": 1},
    ]


@pytest.mark.task7
def test_heading_ends_a_list_item():
    from src.ingestion import _group_words, _strip_cid_words

    words = _strip_cid_words([word("•", 100, x0=60), _body_word("Item", 100, 78),
                              word("Next", 130, x0=60, size=18, bold=True)])
    blocks = _group_words(words, 10.0, 1)
    assert [(b["type"], b.get("list_item", False)) for b in blocks] == [("body", True), ("heading", False)]


@pytest.mark.task7
def test_list_items_without_positions_still_split_at_each_bullet():
    """Hand-built words with no x0/top: no indent check, bullets still split."""
    from src.ingestion import _group_words

    words = [{"text": "a", "size": 10.0, "fontname": "H", "list_start": True},
             {"text": "b", "size": 10.0, "fontname": "H"},
             {"text": "c", "size": 10.0, "fontname": "H", "list_start": True}]
    assert [b["text"] for b in _group_words(words, 10.0, 1)] == ["a b", "c"]
