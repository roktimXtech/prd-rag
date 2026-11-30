"""Pipeline entry point: ingest a PRD and show its blocks, chunks, or retrieval results.

    uv run python main.py                       # demo PRD, extracted blocks
    uv run python main.py path/to/other.pdf     # any PDF
    uv run python main.py --full                # print full text, not previews
    uv run python main.py --chunks              # heading-aware chunks
    uv run python main.py --chunks --strategy fixed --chunk-size 400
    uv run python main.py --ask "Who can manage templates?"
    uv run python main.py --ask "Q1" --ask "Q2" --k 6 --full
    uv run python main.py --ask "Who can manage templates?" --store chroma
"""

import argparse
from collections import Counter

from src.cache import load_or_extract
from src.chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    Chunk,
    fixed_size_chunks,
    heading_aware_chunks,
)
from src.indexing import build_chroma_index, build_index
from src.logger import setup_logging
from src.retrieval import DEFAULT_K, retrieve
from src.vector_store import SearchResult

CHUNKERS = {"section": heading_aware_chunks, "fixed": fixed_size_chunks}
STORES = {"numpy": build_index, "chroma": build_chroma_index}

DEFAULT_PDF = "data/raw/demo_prd.pdf"
PREVIEW_CHARS = 90


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract structured blocks from a PRD PDF.")
    parser.add_argument("pdf", nargs="?", default=DEFAULT_PDF, help=f"PDF path (default: {DEFAULT_PDF})")
    parser.add_argument("--full", action="store_true", help="print full text")
    parser.add_argument("--chunks", action="store_true", help="show chunks instead of blocks")
    parser.add_argument("--strategy", choices=CHUNKERS, default="section",
                        help="chunker: section (heading-aware, default) or fixed (baseline)")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--ask", action="append", metavar="QUESTION",
                        help="retrieve the top-k chunks for a question (repeatable)")
    parser.add_argument("--k", type=int, default=DEFAULT_K,
                        help=f"chunks to retrieve per question (default: {DEFAULT_K})")
    parser.add_argument("--store", choices=STORES, default="numpy",
                        help="vector store for --ask: numpy (exact, default) or chroma (vector DB)")
    args = parser.parse_args()

    setup_logging()
    chunker = CHUNKERS[args.strategy]

    if args.ask:
        if args.k < 1:
            parser.error(f"--k must be at least 1, got {args.k}")
        if any(not q.strip() for q in args.ask):
            parser.error("--ask needs a non-empty question")
        try:
            store = STORES[args.store](args.pdf, chunker=chunker,
                                       chunk_size=args.chunk_size, overlap=args.overlap)
        except ValueError as e:  # bad --chunk-size / --overlap
            parser.error(str(e))
        for question in args.ask:
            print_results(question, retrieve(store, question, args.k), args.full)
        return

    blocks = load_or_extract(args.pdf)

    if args.chunks:
        try:
            chunks = chunker(blocks, args.pdf, args.chunk_size, args.overlap)
        except ValueError as e:  # bad --chunk-size / --overlap: usage error, not a crash
            parser.error(str(e))
        print_chunks(chunks, args.full)
        return

    for b in blocks:
        text = b["text"] if args.full else b["text"].splitlines()[0][:PREVIEW_CHARS]
        print(f"p{b['page']:<3} {b['type']:<8} {text}")

    counts = Counter(b["type"] for b in blocks)
    print(f"\n{len(blocks)} blocks: " + ", ".join(f"{n} {t}" for t, n in sorted(counts.items())))


def print_chunks(chunks: list[Chunk], full: bool) -> None:
    for c in chunks:
        pages = ",".join(map(str, c["pages"]))
        print(f"{c['chunk_id']}  {c['kind']:<5} p{pages:<4} {len(c['text']):>4} chars  "
              f"{' > '.join(c['heading_path']) or '(no heading)'}")
        text = c["text"] if full else c["text"].splitlines()[0][:PREVIEW_CHARS]
        print("    " + text.replace("\n", "\n    ") + "\n")

    sizes = [len(c["text"]) for c in chunks]
    if sizes:
        print(f"{len(chunks)} chunks, {min(sizes)}-{max(sizes)} chars "
              f"(avg {sum(sizes) // len(sizes)})")


def print_results(question: str, results: list[SearchResult], full: bool) -> None:
    print(f"Q: {question}")
    for rank, r in enumerate(results, start=1):
        c = r["chunk"]
        pages = ",".join(map(str, c["pages"]))
        print(f"  {rank}. {r['score']:.3f}  {' > '.join(c['heading_path']) or '(no heading)'}"
              f"  [p{pages}, {c['chunk_id']}]")
        if full:
            print("       " + c["text"].replace("\n", "\n       "))
        else:
            # Collapse newlines so a table preview shows more than its header line.
            flat = " ".join(c["text"].split())
            print(f"       {flat[:PREVIEW_CHARS]}{'…' if len(flat) > PREVIEW_CHARS else ''}")
    print()


if __name__ == "__main__":
    main()
