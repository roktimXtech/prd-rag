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
    uv run python main.py --chat                                       # interactive question loop
    uv run python main.py --schema                                     # extract the database schema
    uv run python main.py --schema --expected tests/fixtures/demo_schema.json
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

from src.cache import DEFAULT_CACHE_DIR, load_or_extract
from src.chat_loop import run_chat, warm_up
from src.chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    Chunk,
    fixed_size_chunks,
    heading_aware_chunks,
)
from src.display import format_answer
from src.indexing import build_chroma_index, build_index
from src.llm import DEFAULT_MODEL, LLMError
from src.logger import setup_logging
from src.rag import Answer, answer
from src.retrieval import DEFAULT_K, retrieve
from src.schema import Schema
from src.schema_compare import compare_schemas, comparison_report
from src.schema_extraction import DEFAULT_MAX_REPAIRS, SchemaExtraction, extract_schema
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
                        help=f"Ollama model for answers and schema (default: {DEFAULT_MODEL})")
    parser.add_argument("--chat", action="store_true", help="interactive question loop")
    parser.add_argument("--schema", action="store_true",
                        help="extract a database schema from the PRD's data requirements")
    parser.add_argument("--section", help="with --schema: exact top-level heading to use (default: auto-detect)")
    parser.add_argument("--expected", type=Path, help="with --schema: score against this expected schema JSON")
    parser.add_argument("--out", type=Path, help="with --schema: where to save the JSON "
                        "(default: data/processed/<pdf>.schema.json)")
    parser.add_argument("--max-repairs", type=int, default=DEFAULT_MAX_REPAIRS,
                        help=f"with --schema: repair attempts on invalid output (default: {DEFAULT_MAX_REPAIRS})")
    args = parser.parse_args()

    modes = [flag for flag, on in (("--chat", args.chat), ("--schema", args.schema),
                                   ("--ask", bool(args.ask)), ("--chunks", args.chunks)) if on]
    if len(modes) > 1:
        parser.error(f"choose one of {', '.join(modes)}")

    setup_logging()
    chunker = CHUNKERS[args.strategy]

    if args.chat:
        run_chat_mode(args, parser, chunker)
        return

    if args.schema:
        run_schema(args, parser, chunker)
        return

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


def run_chat_mode(args: argparse.Namespace, parser: argparse.ArgumentParser, chunker) -> None:
    if not 1 <= args.k <= 20:
        parser.error(f"--k must be between 1 and 20, got {args.k}")
    try:
        store = STORES[args.store](args.pdf, chunker=chunker,
                                   chunk_size=args.chunk_size, overlap=args.overlap)
    except ValueError as e:
        parser.error(str(e))
    print("Loading models...", flush=True)
    try:
        warm_up(args.model)
    except LLMError as e:  # nothing to chat with: say how to fix it
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
    run_chat(store, k=args.k, model=args.model, full=args.full)


def run_schema(args: argparse.Namespace, parser: argparse.ArgumentParser, chunker) -> None:
    """--schema: extract, print, save, optionally score. Exit 1 if the schema is invalid."""
    if args.max_repairs < 0:
        parser.error(f"--max-repairs must be >= 0, got {args.max_repairs}")
    expected = None
    if args.expected:  # read it first: fail fast, before a ~70 s generation
        try:
            expected = Schema.model_validate_json(args.expected.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            parser.error(f"--expected {args.expected}: {e}")
    try:
        store = STORES[args.store](args.pdf, chunker=chunker,
                                   chunk_size=args.chunk_size, overlap=args.overlap)
        x = extract_schema(store, section=args.section, model=args.model, max_repairs=args.max_repairs)
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:  # bad chunk settings, or a --section with no chunks
        parser.error(str(e))

    print_schema(x)
    if x.schema is not None:
        out = args.out or Path(DEFAULT_CACHE_DIR) / f"{Path(args.pdf).stem}.schema.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(x.schema.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"saved: {out}")
    if expected is not None and x.schema is not None:
        print(f"\nCompared with {args.expected}:")
        print(comparison_report(compare_schemas(expected, x.schema)))
    if not x.ok:
        sys.exit(1)


def print_schema(x: SchemaExtraction) -> None:
    status = ("valid" if not x.repaired else f"valid after {len(x.attempts) - 1} repair(s)") if x.ok \
        else f"INVALID after {len(x.attempts)} attempt(s)"
    print(f"Schema from {x.section!r} ({len(x.sources)} chunks): {status}\n")
    if x.schema is not None:
        for t in x.schema.tables:
            print(f"{t.name}  [{t.source_section}]")
            for f in t.fields:
                flags = " ".join(flag for flag, on in (("PK", f.primary_key), ("NULL", f.nullable)) if on)
                values = f" ({', '.join(f.enum_values)})" if f.enum_values else ""
                print(f"  {f.name:<16} {f.type + values:<44} {flags}".rstrip())
            for r in t.relationships:
                print(f"  FK {r.field} -> {r.references_table}.{r.references_field}")
            print()
        if x.schema.assumptions:
            print("assumptions:", *x.schema.assumptions, sep="\n  - ")
    for label, items in (("errors", x.report.errors), ("warnings", x.report.warnings)):
        if items:
            print(f"{label}:", *items, sep="\n  - ")


def print_answer(a: Answer, full: bool) -> None:
    print(format_answer(a, full), end="")


if __name__ == "__main__":
    main()
