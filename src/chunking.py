"""Chunking: turn ordered document blocks into retrieval-sized pieces.

A chunk is the unit of retrieval: we embed each chunk, and at question time
the top-k most similar chunks are pasted into the LLM prompt. So each chunk
must (a) be small enough to be specific, and (b) carry enough metadata to be
understood and cited on its own, away from the rest of the document.
"""

import hashlib
from pathlib import Path
from typing import Literal, TypedDict

from src.ingestion import DocumentBlock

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
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if not 0 <= overlap < chunk_size:
        raise ValueError(f"overlap must be in [0, chunk_size), got {overlap}")

    text, spans = _join_blocks(blocks)
    paths = heading_paths(blocks)
    chunks: list[Chunk] = []

    start = 0
    while start < len(text):
        end = _cut_point(text, start, chunk_size)
        piece = text[start:end].strip()
        if piece:
            covered = [i for i, (s, e) in enumerate(spans) if s < end and e > start]
            kind = "table" if all(blocks[i]["type"] == "table" for i in covered) else "text"
            chunks.append(make_chunk(
                source,
                len(chunks),
                piece,
                pages=[blocks[i]["page"] for i in covered],
                heading_path=paths[covered[0]],  # section the chunk STARTS in
                kind=kind,
            ))
        if end >= len(text):
            break
        start = _next_start(text, start, end, overlap)
    return chunks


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
