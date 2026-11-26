"""Pipeline entry point. For now: ingest a PRD and show the extracted blocks.

    uv run python main.py                       # demo PRD
    uv run python main.py path/to/other.pdf     # any PDF
    uv run python main.py --full                # print full block text, not previews
"""

import argparse
from collections import Counter

from src.cache import load_or_extract
from src.logger import setup_logging

DEFAULT_PDF = "data/raw/demo_prd.pdf"
PREVIEW_CHARS = 90


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract structured blocks from a PRD PDF.")
    parser.add_argument("pdf", nargs="?", default=DEFAULT_PDF, help=f"PDF path (default: {DEFAULT_PDF})")
    parser.add_argument("--full", action="store_true", help="print full block text")
    args = parser.parse_args()

    setup_logging()
    blocks = load_or_extract(args.pdf)

    for b in blocks:
        text = b["text"] if args.full else b["text"].splitlines()[0][:PREVIEW_CHARS]
        print(f"p{b['page']:<3} {b['type']:<8} {text}")

    counts = Counter(b["type"] for b in blocks)
    print(f"\n{len(blocks)} blocks: " + ", ".join(f"{n} {t}" for t, n in sorted(counts.items())))


if __name__ == "__main__":
    main()
