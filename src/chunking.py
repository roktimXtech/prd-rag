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
