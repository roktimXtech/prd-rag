"""Lab 03 - Chunking: cutting the document into retrievable pieces.

    uv run python labs/03_chunking.py [path/to.pdf]      (no LLM needed)

You'll see: why we cut the document at all; a naive fixed-size cut vs a cut that
follows the headings; the metadata each chunk carries; and what actually gets
turned into numbers in Lab 04.
"""

import statistics

import _common as c

from src.cache import load_or_extract
from src.chunking import DEFAULT_CHUNK_SIZE, embedding_text, fixed_size_chunks, heading_aware_chunks
from src.embeddings import count_tokens, max_tokens


def stats(chunks) -> str:
    sizes = [len(ch["text"]) for ch in chunks]
    return (f"{len(chunks):>3} chunks | chars min {min(sizes)}, median {statistics.median(sizes):.0f}, "
            f"max {max(sizes)} | under 40 chars: {sum(s < 40 for s in sizes)}")


def main() -> None:
    args = c.parser(__doc__).parse_args()
    pdf = c.check_pdf(args.pdf)
    blocks = load_or_extract(pdf)
    c.title(f"Lab 03: chunking   ({pdf}, {len(blocks)} blocks)")

    # 1 ------------------------------------------------------------------
    c.step(1, "Why cut the document at all?",
           "Later we pick the few pieces most related to a question and paste only those into "
           "the LLM's prompt. Small, focused pieces match questions precisely. Also, the embedding "
           "model (Lab 04) only reads the first ~256 tokens of a text - anything after is ignored.")
    c.show(f"embedding model limit: {max_tokens()} tokens;  chunk size limit used here: "
           f"{DEFAULT_CHUNK_SIZE} characters (~150-200 tokens)")

    # 2 ------------------------------------------------------------------
    c.step(2, "Two ways to cut",
           "FIXED-SIZE: glue all text together and cut every ~600 characters (with a little "
           "overlap). HEADING-AWARE: one chunk per section, never crossing a heading; each table "
           "and each bullet item is its own chunk. The project uses heading-aware.")
    fixed = fixed_size_chunks(blocks, pdf)
    section = heading_aware_chunks(blocks, pdf)
    c.show("fixed-size     " + stats(fixed))
    c.show("heading-aware  " + stats(section))

    # 3 ------------------------------------------------------------------
    c.step(3, "The problem with fixed-size cuts",
           "A blind cut can glue two sections together, and the chunk is labelled with only the "
           "section it STARTS in - so a search can return the right text under the wrong label.")
    headings = [b["text"] for b in blocks if b["type"] == "heading" and len(b["text"]) > 3]
    mixed = next((ch for ch in fixed if sum(h in ch["text"] for h in headings) >= 2), None)
    if mixed:
        inside = [h for h in headings if h in mixed["text"]]
        c.show(f"chunk {mixed['chunk_id']} is labelled: {' > '.join(mixed['heading_path']) or '(none)'}")
        c.show(f"but contains these section headings: {inside[:4]}")
        c.show(mixed["text"], indent=6, limit=400)
    else:
        c.show("(no fixed-size chunk spans two headings in this PDF)")

    # 4 ------------------------------------------------------------------
    c.step(4, "What a chunk carries besides its text",
           "Each chunk records where it came from: an id, the pages, and the HEADING PATH (the "
           "chain of headings above it). That's what lets an answer say 'see 4.4, page 2'.")
    # A real paragraph under a sub-heading makes the clearest example.
    example = next((ch for ch in section if len(ch["heading_path"]) >= 2 and len(ch["text"]) >= 150
                    and ch["kind"] == "text"), max(section, key=lambda ch: len(ch["text"])))
    for key in ("chunk_id", "kind", "source", "pages", "heading_path"):
        c.show(f"{key:<13} {example[key]}")
    c.show(f"{'text':<13} {example['text'][:200]!r}")

    # 5 ------------------------------------------------------------------
    c.step(5, "What actually gets embedded",
           "The heading path is put IN FRONT of the text before embedding. A paragraph that "
           "never says 'notification sending' still matches that question, because its heading does.")
    c.show(embedding_text(example), indent=6, limit=500)
    worst = max(count_tokens(embedding_text(ch)) for ch in section)
    c.show(f"\nlongest chunk as the model sees it: {worst} tokens (limit {max_tokens()})")

    # 6 ------------------------------------------------------------------
    c.step(6, "Too small is a problem too",
           "Tiny chunks (a lone page number, a 2-word fragment) carry almost no meaning but still "
           "compete for the top results. If 'under 40 chars' above is large, ingestion is "
           "fragmenting this document (see Lab 02, step 6).")
    tiny = [ch for ch in section if len(ch["text"]) < 40]
    for ch in tiny[:8]:
        c.show(f"{ch['text']!r:<45} under: {ch['heading_path'][-1] if ch['heading_path'] else '(none)'}")
    if not tiny:
        c.show("(none in this PDF)")

    c.title("Next: Lab 04 - turning chunks into numbers (embeddings)")


if __name__ == "__main__":
    main()
