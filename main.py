"""Pipeline entry point: ingest a PRD, then inspect it or ask questions about it.

    uv run python main.py                       # demo PRD, extracted blocks
    uv run python main.py path/to/other.pdf     # any PDF
    uv run python main.py --full                # print full text, not previews
    uv run python main.py --chunks              # heading-aware chunks
    uv run python main.py --chunks --strategy fixed --chunk-size 400
    uv run python main.py --ask "Who can manage templates?"           # answer from the LLM
    uv run python main.py --ask "Q1" --ask "Q2" --k 6
    uv run python main.py --ask "..." --retrieval-only --full         # just the retrieved chunks
    uv run python main.py --ask "..." --store chroma --model llama3.2:3b
"""

import argparse
import sys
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
from src.llm import DEFAULT_MODEL, LLMError
from src.logger import setup_logging
from src.rag import Answer, answer
from src.retrieval import DEFAULT_K, retrieve
from src.vector_store import SearchResult

CHUNKERS = {"section": heading_aware_chunks, "fixed": fixed_size_chunks}
STORES = {"numpy": build_index, "chroma": build_chroma_index}

DEFAULT_PDF = "data/raw/demo_prd.pdf"
PREVIEW_CHARS = 90


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions about a PRD PDF (RAG over a local LLM).")
    parser.add_argument("pdf", nargs="?", default=DEFAULT_PDF, help=f"PDF path (default: {DEFAULT_PDF})")
    parser.add_argument("--full", action="store_true", help="print full text")
    parser.add_argument("--chunks", action="store_true", help="show chunks instead of blocks")
    parser.add_argument("--strategy", choices=CHUNKERS, default="section",
                        help="chunker: section (heading-aware, default) or fixed (baseline)")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--ask", action="append", metavar="QUESTION",
                        help="answer a question about the PRD (repeatable)")
    parser.add_argument("--k", type=int, default=DEFAULT_K,
                        help=f"chunks to retrieve per question (default: {DEFAULT_K})")
    parser.add_argument("--store", choices=STORES, default="numpy",
                        help="vector store for --ask: numpy (exact, default) or chroma (vector DB)")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="with --ask: show the retrieved chunks instead of asking the LLM")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Ollama model for answers (default: {DEFAULT_MODEL})")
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
            if args.retrieval_only:
                print_results(question, retrieve(store, question, args.k), args.full)
                continue
            try:
                print_answer(answer(store, question, args.k, model=args.model), args.full)
            except LLMError as e:
                # A setup problem (server down, model missing): the message says
                # how to fix it; a traceback would only bury that.
                print(f"error: {e}", file=sys.stderr)
                sys.exit(1)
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


def print_answer(a: Answer, full: bool) -> None:
    """The answer, then the sources it cited (and, with --full, the uncited ones)."""
    print(f"Q: {a.question}")
    print(f"A: {a.text}\n")
    if a.not_found:
        print("  (no answer in the PRD - nothing to cite)")
    elif not a.grounded:
        print("  warning: this answer cites no valid source - it may not come from the PRD")
    cited = {c.number for c in a.citations}
    if a.citations:
        print("Sources:")
        for c in a.citations:
            print(f"  [S{c.number}] {_location(c.chunk)}")
    if full:
        for n, chunk in enumerate(a.sources, start=1):
            if n not in cited:
                print(f"  (S{n} not cited) {_location(chunk)}")
    if a.invalid_citations:
        print(f"  warning: cites sources that don't exist: "
              + ", ".join(f"[S{n}]" for n in a.invalid_citations))
    llm = f"{a.llm.model}, {a.llm.seconds:.1f}s" if a.llm else "LLM not called"
    print(f"  ({llm}, {len(a.sources)} sources shown)\n")


def _location(chunk: Chunk) -> str:
    pages = ", ".join(map(str, chunk["pages"]))
    section = " > ".join(chunk["heading_path"]) or "(no heading)"
    return f"{section} (p{pages})"


if __name__ == "__main__":
    main()
