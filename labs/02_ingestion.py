"""Lab 02 - Turning a PDF into text the system can use (ingestion).

    uv run python labs/02_ingestion.py [path/to.pdf]      (no LLM needed)

You'll see: a PDF is positioned characters, not paragraphs; headings are GUESSED
from font size and boldness; tables are rebuilt from drawn lines; and where those
guesses go wrong on a real document.
"""

from collections import Counter

import pdfplumber

import _common as c

from src.ingestion import _body_baseline, _is_heading, extract_structured, extract_text


def main() -> None:
    args = c.parser(__doc__).parse_args()
    pdf = c.check_pdf(args.pdf)
    c.title(f"Lab 02: ingestion   ({pdf})")

    # 1 ------------------------------------------------------------------
    c.step(1, "What a plain text dump looks like",
           "extract_text() just asks pdfplumber for each page's text. Readable, but flat: "
           "nothing says which line is a heading, a table row, or a page number.")
    c.show(extract_text(pdf).strip()[:700], limit=700)

    # 2 ------------------------------------------------------------------
    c.step(2, "What a PDF really contains: words with positions and fonts",
           "Underneath, a PDF is characters placed at x/y coordinates with a font and size. "
           "Everything else (headings, paragraphs, tables) has to be reconstructed from that.")
    with pdfplumber.open(pdf) as f:
        words = f.pages[0].extract_words(extra_attrs=["size", "fontname"])
    print(f"    {'word':<18}{'size':>6}  {'font':<24}{'x':>7}{'top':>8}")
    for w in words[:14]:
        print(f"    {w['text'][:17]:<18}{w['size']:>6.1f}  {w['fontname'][-23:]:<24}{w['x0']:>7.1f}{w['top']:>8.1f}")

    # 3 ------------------------------------------------------------------
    c.step(3, "Guessing headings from font size and bold",
           "The project finds the most common font size (the 'body' size) and treats words "
           "that are bigger, or bold, as heading text. It's a heuristic - a smart guess.")
    blocks = extract_structured(pdf)
    with pdfplumber.open(pdf) as f:
        all_words = [w for p in f.pages for w in p.extract_words(extra_attrs=["size", "fontname"])]
    baseline = _body_baseline(all_words)
    sizes = Counter(round(w["size"], 1) for w in all_words)
    c.show(f"font sizes used (size: word count): {dict(sizes.most_common(6))}")
    c.show(f"body baseline = {baseline}pt  ->  anything larger or bold counts as heading text")
    c.show(f"e.g. the first word {all_words[0]['text']!r} ({all_words[0]['size']:.1f}pt) "
           f"is heading text? {_is_heading(all_words[0], baseline)}")

    # 4 ------------------------------------------------------------------
    c.step(4, "The result: an ordered list of typed blocks",
           "extract_structured() combines the guesses into blocks: heading (with a level), "
           "body (paragraphs or bullet items), and table. This is what everything later uses.")
    kinds = Counter(b["type"] for b in blocks)
    c.show(f"{len(blocks)} blocks: {dict(kinds)}, "
           f"{sum(1 for b in blocks if b.get('list_item'))} of the body blocks are bullet items")
    for b in blocks[:16]:
        label = f"heading L{b.get('level', '?')}" if b["type"] == "heading" else b["type"] + ("*" if b.get("list_item") else "")
        c.show(f"p{b['page']:<3}{label:<12}{b['text'].splitlines()[0][:70]}")
    c.note("'*' marks a bullet item. Levels come from font size: biggest heading font = level 1.")

    # 5 ------------------------------------------------------------------
    c.step(5, "Tables are rebuilt from the lines drawn around cells",
           "pdfplumber finds ruled tables; the project stores them as Markdown text plus the "
           "structured rows. Tables WITHOUT drawn lines aren't detected.")
    table = next((b for b in blocks if b["type"] == "table"), None)
    if table:
        c.show(f"first table (page {table['page']}), as Markdown:")
        c.show(table["text"], indent=6, limit=600)
    else:
        c.show("(no ruled tables found in this PDF)")

    # 6 ------------------------------------------------------------------
    c.step(6, "Where the guesses go wrong",
           "Heuristics tuned on one document misfire on others. These are blocks that LOOK "
           "like extraction mistakes. Every one of them affects chunking and answers later.")
    page_numbers = [b for b in blocks if b["type"] == "body" and b["text"].strip().isdigit()]
    tiny_headings = [b for b in blocks if b["type"] == "heading" and len(b["text"].strip()) <= 3]
    lowercase_headings = [b for b in blocks if b["type"] == "heading" and b["text"][:1].islower()]
    c.show(f"page numbers kept as text blocks: {len(page_numbers)}  {[b['text'] for b in page_numbers][:10]}")
    c.show(f"'headings' of 3 characters or less: {len(tiny_headings)}  {[b['text'] for b in tiny_headings][:10]}")
    c.show(f"'headings' starting lowercase (often a bold word mid-sentence): {len(lowercase_headings)}")
    for b in lowercase_headings[:5]:
        c.show(f"p{b['page']}: {b['text'][:70]!r}", indent=8)
    if not (page_numbers or tiny_headings or lowercase_headings):
        c.note("None found - this PDF suits the heuristics. Try the Tooth Truth SoW or the Rental PRD.")
    else:
        c.note("Bold words in the middle of a sentence become 'headings' and cut the sentence in "
               "two. Ingestion quality limits everything downstream: retrieval can't find what "
               "extraction broke apart.")

    c.title("Next: Lab 03 - cutting the blocks into chunks")


if __name__ == "__main__":
    main()
