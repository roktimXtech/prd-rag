import pdfplumber
import logging
import re
from collections import Counter, defaultdict
from typing import Literal, NotRequired, TypedDict

logger = logging.getLogger(__name__)

# "(cid:127)" is how pdfminer spells a glyph it can't map to Unicode, typically
# a bullet or symbol from an embedded font. It carries no meaning for RAG.
CID_PATTERN = re.compile(r"\(cid:\d+\)")

# Header/footer zone: the top/bottom slice of each page, as a fraction of page
# height. 7% of US Letter (792pt) is ~55pt. Demo PRD headings start at 63.7pt,
# so they are outside it (they'd also need to repeat to be removed).
MARGIN_RATIO = 0.07

# A heading line that starts more than this many font-sizes below the previous
# line's bottom edge is a *new* heading, not a wrapped continuation.
# Measured on demo_prd.pdf: wrapped lines have a gap of ~0.4x size,
# separate stacked headings ~0.84x size.
HEADING_GAP_RATIO = 0.5

BlockType = Literal["heading", "body", "table"]

class DocumentBlock(TypedDict):
    text: str  # for tables: a Markdown rendering, so every block is embeddable text
    type: BlockType
    page: int
    rows: NotRequired[list[list[str]]]  # tables only: the structured cells (rows[0] = header)
    level: NotRequired[int]  # headings only: 1 = largest heading font in the document

class TableBlock(TypedDict):
    rows: list[list[str]]  # rows[0] is the header row
    page: int
    # (x0, top, x1, bottom) in PDF points. Task 6 uses this to drop the table's
    # words from the heading/body stream and to place the table in reading order.
    bbox: tuple[float, float, float, float]

class WordDict(TypedDict):
    text: str
    size: float
    fontname: str
    x0: NotRequired[float]
    x1: NotRequired[float]
    # Position in PDF points (top/bottom measured from the top of the page).
    # pdfplumber always provides these; they're optional so hand-built test
    # words can omit them.
    top: NotRequired[float]
    bottom: NotRequired[float]

def extract_text(filepath: str) -> str:
    """ 
        Takes a pdf file and returns the extracted text
    """
    extracted_text = []
    with pdfplumber.open(filepath) as f:
        for page in f.pages:
            texts = page.extract_text() or ""
            if not texts.strip():
                logger.warning("No extractable text on page %d", page.page_number)
            extracted_text.append(f"\n--- Page {page.page_number} ---\n" + texts)
    return "".join(extracted_text)

def extract_structured(filepath: str) -> list[DocumentBlock]:
    """ 
        Takes a pdf file and returns one ordered list of heading, body and
        table blocks, in reading order
    """
    # Pass 1: collect each page's tables and the words that are NOT inside them.
    # The baseline needs every page's words before any page can be classified.
    pages = []
    with pdfplumber.open(filepath) as f:
        for page in f.pages:
            tables = _page_tables(page)
            raw_words = page.extract_words(extra_attrs=["size", "fontname"])
            if not raw_words and not tables:
                # Blank or scanned (image-only) page: nothing pdfplumber can read.
                logger.warning("No extractable text on page %d", page.page_number)
            words = [
                w for w in raw_words
                if not any(_inside(w, t["bbox"]) for t in tables)
            ]
            pages.append({
                "page": page.page_number,
                "height": page.height,
                "words": _strip_cid_words(words),
                "tables": tables,
            })

    # Cleanup that needs the whole document (repetition across pages), then
    # per-page cleanup. Both run before classification so artifacts can't
    # distort the baseline or become fake headings.
    _remove_repeated_margins(pages)
    for p in pages:
        p["words"] = _join_hyphenated(p["words"])

    all_words = [w for p in pages for w in p["words"]]
    if not all_words and not any(p["tables"] for p in pages):
        # Every page was empty: almost certainly a scanned PDF. Say so loudly,
        # otherwise the pipeline would carry on and "answer" from nothing.
        logger.warning(
            "No extractable text in %s - is it a scanned PDF? OCR would be needed.", filepath
        )
    if not all_words:
        # Nothing but tables (or nothing at all): there's no body text to
        # measure a baseline from, and no words to classify with it anyway.
        return [_table_to_block(t) for p in pages for t in p["tables"]]
    baseline = _body_baseline(all_words)
    levels = _heading_levels(all_words, baseline)

    # Pass 2: classify and interleave, page by page.
    blocks: list[DocumentBlock] = []
    for p in pages:
        blocks.extend(_interleave(p["words"], p["tables"], baseline, p["page"], levels))
    return blocks

def _heading_levels(words: list[WordDict], baseline: float) -> dict[float, int]:
    """Map each heading font size to a level: biggest = 1, next = 2, ...

    Demo PRD: 18pt -> 1 ("1. Overview"), 14pt -> 2 ("4.1 Notification Sending").
    A bold heading at body size gets the deepest level, which is usually right.
    Like the baseline, this is derived from the document, not hardcoded.
    """
    sizes = {round(w["size"], 1) for w in words if _is_heading(w, baseline)}
    return {size: i for i, size in enumerate(sorted(sizes, reverse=True), start=1)}

def _strip_cid(text: str) -> str:
    """Remove "(cid:###)" glyph placeholders and tidy the leftover whitespace."""
    return " ".join(CID_PATTERN.sub(" ", text).split())

def _strip_cid_words(words: list[WordDict]) -> list[WordDict]:
    """Strip cid placeholders from each word; drop words that were nothing but one.

    Bullets are dropped rather than turned into "-": a list then reads as one
    paragraph of sentences, which embeds fine and keeps a section together.
    """
    cleaned = []
    for w in words:
        text = _strip_cid(w["text"])
        if text:
            cleaned.append({**w, "text": text})
    return cleaned

def _remove_repeated_margins(pages: list[dict]) -> None:
    """Remove running headers/footers, in place.

    A line is treated as a header/footer only if BOTH:
      - it sits in the top or bottom MARGIN_RATIO slice of the page, and
      - the same text (digits ignored, so "Page 2 of 9" matches "Page 3 of 9")
        appears in that same zone on at least half the pages (and at least 2).
    Requiring repetition is the important safety net: a real heading near the
    top of one page is never removed just for being near the top.
    """
    def line_key(word: WordDict) -> float:
        return round(word["top"])  # words on the same line share their top edge

    # For each page: {(zone, normalised line text): [words on that line]}
    margin_lines: list[dict] = []
    for p in pages:
        lines = defaultdict(list)
        for w in p["words"]:
            if "top" in w:
                lines[line_key(w)].append(w)
        found = {}
        for line_words in lines.values():
            top = min(w["top"] for w in line_words)
            bottom = max(w["bottom"] for w in line_words)
            if bottom <= p["height"] * MARGIN_RATIO:
                zone = "header"
            elif top >= p["height"] * (1 - MARGIN_RATIO):
                zone = "footer"
            else:
                continue
            text = " ".join(w["text"] for w in line_words)
            found[(zone, re.sub(r"\d+", "#", text))] = line_words
        margin_lines.append(found)

    page_counts = Counter(key for found in margin_lines for key in found)
    threshold = max(2, len(pages) / 2)
    repeated = {key for key, n in page_counts.items() if n >= threshold}
    if not repeated:
        return

    for p, found in zip(pages, margin_lines):
        drop = {id(w) for key in repeated & found.keys() for w in found[key]}
        p["words"] = [w for w in p["words"] if id(w) not in drop]
    logger.info("Removed repeated header/footer lines: %s", sorted(t for _, t in repeated))

def _join_hyphenated(words: list[WordDict]) -> list[WordDict]:
    """Re-join words split across a line break: "notifi-" + "cation" -> "notification".

    Only joins when the hyphen is at the end of a line AND the next word starts
    lowercase. That skips "-" used as a dash and "API-" + "Gateway"-style
    breaks. Known limitation: a real compound broken at its own hyphen
    ("self-" / "service") becomes "selfservice"; telling those apart needs a
    dictionary, which isn't worth it for a demo.
    """
    out: list[WordDict] = []
    for w in words:
        prev = out[-1] if out else None
        if (
            prev is not None
            and "top" in prev and "top" in w
            and w["top"] - prev["top"] > prev["size"] / 2  # w starts a new line
            and len(prev["text"]) > 1 and prev["text"].endswith("-")
            and prev["text"][-2].isalpha()
            and w["text"][:1].islower()
        ):
            out[-1] = {**w, "text": prev["text"][:-1] + w["text"]}
        else:
            out.append(w)
    return out

def _inside(word: WordDict, bbox: tuple[float, float, float, float]) -> bool:
    """Is the word's centre point inside the table's bounding box?

    The centre (not the edges) is used so a word that touches a table's
    border line by a fraction of a point isn't wrongly swallowed.
    """
    x0, top, x1, bottom = bbox
    cx = (word["x0"] + word["x1"]) / 2
    cy = (word["top"] + word["bottom"]) / 2
    return x0 <= cx <= x1 and top <= cy <= bottom

def _interleave(
    words: list[WordDict],
    tables: list[TableBlock],
    baseline: float,
    page: int,
    heading_levels: dict[float, int] | None = None,
) -> list[DocumentBlock]:
    """Place each table between the text above it and the text below it.

    pdfplumber returns words top-to-bottom, so we cut the word stream at each
    table's top edge: words above the cut become heading/body blocks, then the
    table goes in, then we continue with the rest.
    Assumes tables span the text column (true for typical PRDs); text sitting
    *beside* a table would be placed after it.
    """
    blocks: list[DocumentBlock] = []
    remaining = words
    for table in sorted(tables, key=lambda t: t["bbox"][1]):
        table_top = table["bbox"][1]
        above = [w for w in remaining if w.get("top", 0.0) < table_top]
        remaining = [w for w in remaining if w.get("top", 0.0) >= table_top]
        blocks.extend(_group_words(above, baseline, page, heading_levels))
        blocks.append(_table_to_block(table))
    blocks.extend(_group_words(remaining, baseline, page, heading_levels))
    return blocks

def _table_to_block(table: TableBlock) -> DocumentBlock:
    return DocumentBlock(
        text=_table_to_markdown(table["rows"]),
        type="table",
        page=table["page"],
        rows=table["rows"],
    )

def _table_to_markdown(rows: list[list[str]]) -> str:
    """Render rows as a Markdown table (first row = header).

    | Field | Type | Description |
    | --- | --- | --- |
    | id | UUID | Unique identifier |
    """
    def line(cells: list[str]) -> str:
        # A literal "|" inside a cell would be read as a column break.
        return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"

    header, *body = rows
    return "\n".join([line(header), line(["---"] * len(header)), *map(line, body)])

def extract_tables(filepath: str) -> list[TableBlock]:
    """
        Takes a pdf file and returns every table found, in page order,
        with row/column structure preserved
    """
    tables: list[TableBlock] = []
    with pdfplumber.open(filepath) as f:
        for page in f.pages:
            tables.extend(_page_tables(page))
    logger.info("Extracted %d table(s) from %s", len(tables), filepath)
    return tables

def _page_tables(page) -> list[TableBlock]:
    """Tables on one already-open page (Task 6 reuses this without reopening the PDF)."""
    blocks: list[TableBlock] = []
    # Default strategy finds tables from drawn ruling lines. Reliable on ruled
    # tables like the demo PRD's; borderless tables are NOT detected.
    for table in page.find_tables():
        rows = [[_clean_cell(cell) for cell in row] for row in table.extract()]
        rows = [row for row in rows if any(row)]  # drop fully empty rows
        if not rows:
            continue
        blocks.append(TableBlock(
            rows=rows,
            page=page.page_number,
            bbox=tuple(round(v, 1) for v in table.bbox),
        ))
    return blocks

def _clean_cell(cell: str | None) -> str:
    """None (empty/merged cell) -> "", and a cell wrapped over several lines -> one line."""
    if cell is None:
        return ""
    return _strip_cid(cell)  # also collapses whitespace / wrapped lines

def _body_baseline(words: list[WordDict]) -> float:
    if not len(words):
        raise ValueError
    font_sizes = [round(word["size"], 1) for word in words]
    baseline = Counter(font_sizes).most_common(1)[0][0]
    return baseline

def _is_heading(word: WordDict, baseline: float) -> bool:
    return round(word["size"], 1) > baseline or "bold" in word["fontname"].lower()

def _starts_new_heading(
    word: WordDict, size: float, prev_size: float | None, prev_bottom: float | None
) -> bool:
    """Should this heading word start a new heading block?

    Stacked headings are all type "heading", so the type check alone would glue
    them together. Two signals split them:
      1. Font size changed (18pt title -> 14pt subtitle).
      2. Vertical gap: the word starts well below the previous word's bottom edge.
         Words on the same line have a negative gap (top is above prev bottom);
         a wrapped heading's next line has a small gap; a separate heading has a
         large one. This catches same-size headings stacked on top of each other.
    Body text never goes through this check, so paragraphs aren't split per line.
    """
    if size != prev_size:
        return True
    top = word.get("top")
    if top is None or prev_bottom is None:
        return False  # no position info (e.g. hand-built test words): size rule only
    return top - prev_bottom > HEADING_GAP_RATIO * size


def _group_words(
    words: list[WordDict],
    baseline: float,
    page: int,
    heading_levels: dict[float, int] | None = None,
) -> list[DocumentBlock]:
    """Merge consecutive same-type words into blocks.

    If heading_levels (font size -> level) is given, heading blocks get a "level".
    """
    blocks: list[DocumentBlock] = []
    pending: list[str] = []
    pending_type: Literal["heading", "body"] | None = None
    pending_size: float | None = None
    pending_bottom: float | None = None  # bottom edge of the last word added

    def flush() -> None:
        nonlocal pending, pending_type, pending_size, pending_bottom
        if pending_type is not None:
            text = " ".join(pending).strip()
            if text:
                block = DocumentBlock(text=text, type=pending_type, page=page)
                # A heading block is always one font size (size changes split it).
                if pending_type == "heading" and heading_levels and pending_size in heading_levels:
                    block["level"] = heading_levels[pending_size]
                blocks.append(block)
        pending = []
        pending_type = None
        pending_size = None
        pending_bottom = None

    for word in words:
        word_type: Literal["heading", "body"] = (
            "heading" if _is_heading(word, baseline) else "body"
        )
        size = round(word["size"], 1)
        if pending_type is not None and (
            word_type != pending_type
            or (word_type == "heading" and _starts_new_heading(word, size, pending_size, pending_bottom))
        ):
            flush()
        pending_type = word_type
        pending_size = size
        pending_bottom = word.get("bottom")
        pending.append(word["text"])

    flush()
    return blocks
