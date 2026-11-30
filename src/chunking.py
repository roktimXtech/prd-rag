"""Chunking: turn ordered document blocks into retrieval-sized pieces.

A chunk is the unit of retrieval: we embed each chunk, and at question time
the top-k most similar chunks are pasted into the LLM prompt. So each chunk
must (a) be small enough to be specific, and (b) carry enough metadata to be
understood and cited on its own, away from the rest of the document.
"""

import hashlib
import logging
from pathlib import Path
from typing import Literal, TypedDict

from src.ingestion import DocumentBlock, table_to_markdown

logger = logging.getLogger(__name__)

HEADING_SEPARATOR = " > "
BLOCK_SEPARATOR = "\n\n"

# Sized for the embedding model, not by feel. all-MiniLM-L6-v2 truncates input
# at 256 tokens. Prose is ~4 chars/token, Markdown tables nearer 3 (every "|"
# and "---" is a token). Worst case with a ~70-char heading header:
# (600 + 70) / 3 ~= 223 tokens < 256. At 800 chars it would be ~290: the tail
# would be silently cut off and never retrievable. Verified with the real
# tokenizer in Epic 3.
DEFAULT_CHUNK_SIZE = 600
# Overlap repeats the end of one chunk at the start of the next, so a sentence
# cut at a boundary still appears whole in at least one chunk. ~15% is typical.
DEFAULT_OVERLAP = 100


class Chunk(TypedDict):
    chunk_id: str             # "demo_prd:0007:3f2a9c1e" (see make_chunk_id)
    text: str                 # the content itself; what the LLM reads as context
    kind: Literal["text", "table"]
    source: str               # PDF file name, for citations: "demo_prd.pdf"
    pages: list[int]          # sorted, unique; a chunk can span a page break
    heading_path: list[str]   # ["4. Functional Requirements", "4.1 Notification Sending"]


def make_chunk_id(source: str, index: int, text: str) -> str:
    """Readable, deterministic id: <pdf stem>:<position>:<content hash>.

    - Deterministic (no random UUIDs): re-chunking the same PDF gives the same
      ids, so logs, tests and cached embeddings stay comparable across runs.
    - Position makes ids readable and sortable in document order.
    - The short content hash changes when the text does, so a later embedding
      cache can tell "same chunk" from "chunk 7 now says something else".
    """
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"{Path(source).stem}:{index:04d}:{digest}"


def make_chunk(
    source: str,
    index: int,
    text: str,
    pages: list[int],
    heading_path: list[str],
    kind: Literal["text", "table"] = "text",
) -> Chunk:
    """Build a Chunk, normalising its metadata so every chunker produces the same shape."""
    return Chunk(
        chunk_id=make_chunk_id(source, index, text),
        text=text,
        kind=kind,
        source=Path(source).name,
        pages=sorted(set(pages)),
        heading_path=list(heading_path),
    )


def heading_paths(blocks: list[DocumentBlock]) -> list[list[str]]:
    """The heading path in effect at each block (one entry per block).

    Walks the blocks keeping a stack of open headings. A new heading of
    level L closes every open heading of level >= L, then opens itself:

        1. Overview                 -> [1. Overview]
        4. Functional Requirements  -> [4. Functional Requirements]
        4.1 Notification Sending    -> [4. Functional..., 4.1 Notification Sending]
        (body)                      -> [4. Functional..., 4.1 Notification Sending]
        4.2 Notification Templates  -> [4. Functional..., 4.2 Notification Templates]

    The path carries across page breaks, so the NotificationLog table on page 4
    still knows it belongs to "5.4 NotificationLog" from page 3.
    A heading block's own path includes itself.
    """
    stack: list[tuple[int, str]] = []  # (level, heading text)
    paths: list[list[str]] = []
    for block in blocks:
        if block["type"] == "heading":
            # No level (e.g. hand-built blocks): nest it under whatever is open.
            level = block.get("level", len(stack) + 1)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, block["text"]))
        paths.append([text for _, text in stack])
    return paths


def embedding_text(chunk: Chunk) -> str:
    """The text we will actually embed (Epic 3): heading path + content.

    A chunk like "Developers can send a notification by calling POST ..." never
    says "Notification Sending". Prepending its headings puts that context into
    the vector, so a query about "notification sending" still finds it. The
    LLM prompt (Epic 5) can show the same header for citations.
    """
    if not chunk["heading_path"]:
        return chunk["text"]
    return HEADING_SEPARATOR.join(chunk["heading_path"]) + "\n\n" + chunk["text"]


# ---------------------------------------------------------------------------
# Strategy 1 (baseline): fixed-size character windows with overlap
# ---------------------------------------------------------------------------


def fixed_size_chunks(
    blocks: list[DocumentBlock],
    source: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Slide a fixed-size window over the whole document's text.

    Deliberately structure-blind: blocks are joined into one long string and
    cut every ~chunk_size characters, ignoring headings and tables. That makes
    it the baseline the heading-aware chunker (Task 3) has to beat. Its known
    weaknesses, visible on the demo PRD:
      - a chunk can straddle two sections (its heading_path only names the
        section it *starts* in),
      - a Markdown table can be cut mid-row, separating values from headers.

    Cuts are snapped to whitespace so words are never split (unless a single
    "word" is longer than chunk_size, which then gets a hard cut).
    """
    _validate_sizes(chunk_size, overlap)
    text, spans = _join_blocks(blocks)
    paths = heading_paths(blocks)
    chunks: list[Chunk] = []

    for start, end in _windows(text, chunk_size, overlap):
        covered = _covered(spans, start, end)
        kind = "table" if all(blocks[i]["type"] == "table" for i in covered) else "text"
        chunks.append(make_chunk(
            source,
            len(chunks),
            text[start:end].strip(),
            pages=[blocks[i]["page"] for i in covered],
            heading_path=paths[covered[0]],  # section the chunk STARTS in
            kind=kind,
        ))
    return chunks


def _validate_sizes(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if not 0 <= overlap < chunk_size:
        raise ValueError(f"overlap must be in [0, chunk_size), got {overlap}")


def _windows(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    """(start, end) offsets of overlapping, word-aligned windows over text.

    Shared by both chunkers so they cut text identically. Windows that would
    contain only whitespace are skipped.
    """
    windows: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = _cut_point(text, start, chunk_size)
        if text[start:end].strip():
            windows.append((start, end))
        if end >= len(text):
            break
        start = _next_start(text, start, end, overlap)
    return windows


def _covered(spans: list[tuple[int, int]], start: int, end: int) -> list[int]:
    """Indices of the blocks whose text overlaps the [start, end) slice."""
    return [i for i, (s, e) in enumerate(spans) if s < end and e > start]


def _join_blocks(blocks: list[DocumentBlock]) -> tuple[str, list[tuple[int, int]]]:
    """Concatenate block texts, remembering where each block landed.

    Returns the full text and, per block, its (start, end) character offsets,
    so any slice of the text can be mapped back to its blocks (for pages and
    heading paths).
    """
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    for i, block in enumerate(blocks):
        if i:
            parts.append(BLOCK_SEPARATOR)
            pos += len(BLOCK_SEPARATOR)
        parts.append(block["text"])
        spans.append((pos, pos + len(block["text"])))
        pos += len(block["text"])
    return "".join(parts), spans


def _cut_point(text: str, start: int, chunk_size: int) -> int:
    """End offset for a window starting at `start`: as far as chunk_size allows,
    pulled back to the last whitespace so no word is split."""
    hard_end = start + chunk_size
    if hard_end >= len(text):
        return len(text)
    if text[hard_end].isspace():
        return hard_end  # the window ends exactly at a word boundary
    # Search only the back half of the window: snapping further back would
    # make chunks much smaller than asked for.
    snap = max(text.rfind(c, start + chunk_size // 2, hard_end) for c in " \n\t")
    return snap if snap != -1 else hard_end  # one giant "word": hard cut


def _next_start(text: str, start: int, end: int, overlap: int) -> int:
    """Where the next window begins: `overlap` chars before this one ended,
    moved forward to the start of a word so the next chunk doesn't begin
    with half a word."""
    nxt = end - overlap
    while nxt < end and nxt > 0 and not text[nxt - 1].isspace():
        nxt += 1
    return max(nxt, start + 1)  # always make progress, even with odd inputs


# ---------------------------------------------------------------------------
# Strategy 2: heading-aware chunking (one chunk per section)
# ---------------------------------------------------------------------------


def heading_aware_chunks(
    blocks: list[DocumentBlock],
    source: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Chunk along the document's own structure instead of a blind window.

    Rules:
      1. A chunk never crosses a heading: each section's prose becomes its own
         chunk, however short. Small chunks match questions precisely and get
         an exact heading_path.
      2. A section longer than chunk_size is split with the same overlapping
         windows as the baseline - but only *within* that section.
      3. Each table is a chunk of its own, never merged with prose, so its rows
         stay with their header row. Oversized tables are split by row with
         the header repeated in every piece (see table_pieces).
      3b. Each bullet-list item (block with list_item=True) is a chunk of its
         own. A list packs unrelated requirements together; merged, the one a
         question is about gets averaged away (Epic 4 retrieval finding).
      4. Heading text is NOT repeated in chunk text: it lives in heading_path
         and reaches the embedding via embedding_text(). The exception is a
         heading with nothing under it (e.g. the PRD's subtitle), which becomes
         a chunk of its own so its text isn't lost.
    """
    _validate_sizes(chunk_size, overlap)
    paths = heading_paths(blocks)
    chunks: list[Chunk] = []
    prose: list[int] = []  # indices of consecutive body blocks in the current section

    def add(text: str, pages: list[int], path: list[str], kind: Literal["text", "table"]) -> None:
        chunks.append(make_chunk(source, len(chunks), text, pages, path, kind))

    def flush_prose() -> None:
        """Emit the pending section prose as one chunk, or several if too long."""
        if not prose:
            return
        section = [blocks[i] for i in prose]
        text, spans = _join_blocks(section)
        path = paths[prose[0]]  # identical for every block in the run
        for start, end in _windows(text, chunk_size, overlap):
            covered = _covered(spans, start, end)
            add(text[start:end].strip(), [section[i]["page"] for i in covered], path, "text")
        prose.clear()

    for i, block in enumerate(blocks):
        if block["type"] == "heading":
            flush_prose()
            if _is_empty_leaf(i, blocks, paths):
                add(block["text"], [block["page"]], paths[i], "text")
        elif block["type"] == "table":
            flush_prose()
            for piece in table_pieces(block, chunk_size, overlap):
                add(piece, [block["page"]], paths[i], "table")
        elif block.get("list_item"):
            # Each bullet is its own chunk: one requirement = one vector, so it
            # isn't averaged together with unrelated neighbours.
            flush_prose()
            prose.append(i)
            flush_prose()
        else:
            prose.append(i)
    flush_prose()
    return chunks


def _is_empty_leaf(i: int, blocks: list[DocumentBlock], paths: list[list[str]]) -> bool:
    """True if heading i has no content and no sub-headings under it.

    That's the case when the next block is a heading that *closes* it (its
    path no longer starts with heading i's path), or the document ends.
    A parent like "4. Functional Requirements", followed directly by
    "4.1 ...", is NOT a leaf: its text lives on in its children's paths.
    """
    if i + 1 == len(blocks):
        return True
    nxt = blocks[i + 1]
    return nxt["type"] == "heading" and paths[i + 1][: len(paths[i])] != paths[i]


# ---------------------------------------------------------------------------
# Table chunking: whole if it fits, otherwise split by row with header repeated
# ---------------------------------------------------------------------------


def table_pieces(block: DocumentBlock, chunk_size: int, overlap: int = 0) -> list[str]:
    """Chunk texts for one table block.

    - Fits in chunk_size -> the whole table, unchanged (every demo PRD table).
    - Too big -> groups of whole rows, each re-rendered as a complete Markdown
      table WITH the header row. A piece like "| status | Enum(...) | ... |" is
      meaningless on its own; with "| Field | Type | Description |" above it,
      the LLM (and the embedding) can tell which value is the field, the type,
      and the description.
    - No overlap between pieces: rows are self-contained, so repeating rows
      would only duplicate content. (`overlap` is used only by the fallback.)
    - Fallback: a single row too long to fit even alone (or a table block with
      no structured rows) can't be split by row, so its text is windowed like
      prose. Structure is lost for that piece, but the content still gets
      embedded instead of being silently truncated by the model.
    """
    text = block["text"]
    rows = block.get("rows")
    if len(text) <= chunk_size:
        return [text]
    if not rows:
        return _window_texts(text, chunk_size, overlap)

    header, *body = rows
    pieces: list[str] = []
    current: list[list[str]] = []

    def emit(group: list[list[str]]) -> None:
        rendered = table_to_markdown([header, *group])
        if len(rendered) <= chunk_size:
            pieces.append(rendered)
        else:  # header + one row already too long
            logger.warning(
                "Table row too long to keep as a table (%d chars > %d); splitting it as text",
                len(rendered), chunk_size,
            )
            pieces.extend(_window_texts(rendered, chunk_size, overlap))

    for row in body:
        # Greedy packing: add rows while the rendered table still fits.
        if current and len(table_to_markdown([header, *current, row])) > chunk_size:
            emit(current)
            current = []
        current.append(row)
    if current or not body:
        emit(current)
    return pieces


def _window_texts(text: str, chunk_size: int, overlap: int) -> list[str]:
    return [text[s:e].strip() for s, e in _windows(text, chunk_size, overlap)]
