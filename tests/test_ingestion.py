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
    for i, b in enumerate(blocks):
        assert set(b) == {"text", "type", "page"}, f"block {i} has keys {set(b)}"
        assert isinstance(b["text"], str), f"block {i} text is {type(b['text'])}"
        assert b["type"] in ("heading", "body"), f"block {i} type is {b['type']!r}"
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

        def extract_words(self, **kwargs):
            return [
                word("BIG", 44.0, bold=True),
                word("this", 30.0),
                word("is", 30.0),
                word("body", 30.0),
                word("text", 30.0),
            ]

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
        {"text": "BIG", "type": "heading", "page": 1},
        {"text": "this is body text", "type": "body", "page": 1},
    ], f"got {result}"
