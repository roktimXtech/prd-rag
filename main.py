"""Pipeline entry point. For now: ingest a PRD and show its blocks or chunks.

    uv run python main.py                       # demo PRD, extracted blocks
    uv run python main.py path/to/other.pdf     # any PDF
    uv run python main.py --full                # print full text, not previews
    uv run python main.py --chunks              # heading-aware chunks
    uv run python main.py --chunks --strategy fixed --chunk-size 400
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
from src.logger import setup_logging

CHUNKERS = {"section": heading_aware_chunks, "fixed": fixed_size_chunks}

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
    args = parser.parse_args()

    setup_logging()
    blocks = load_or_extract(args.pdf)

    if args.chunks:
        chunker = CHUNKERS[args.strategy]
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


if __name__ == "__main__":
    main()
