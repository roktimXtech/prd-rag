"""Text formatting for answers, shared by the one-shot CLI and the chat loop.

Returns strings instead of printing, so callers decide where text goes
(stdout, a test's buffer, later a UI).
"""

from src.chunking import Chunk
from src.rag import Answer


def location(chunk: Chunk) -> str:
    """'4. Functional Requirements > 4.4 Delivery Tracking (p2)'"""
    pages = ", ".join(map(str, chunk["pages"]))
    section = " > ".join(chunk["heading_path"]) or "(no heading)"
    return f"{section} (p{pages})"


def format_answer(a: Answer, full: bool = False, show_question: bool = True) -> str:
    """The answer, then the sources it cited (with full=True, also the uncited ones)."""
    out: list[str] = []
    if show_question:
        out.append(f"Q: {a.question}")
    out.append(f"A: {a.text}\n")
    if a.hedged:
        out.append("  (the PRD doesn't answer this directly"
                   + (" - the sources below show what it does say)" if a.citations else ")"))
    elif a.not_found:
        out.append("  (no answer in the PRD - nothing to cite)")
    elif not a.grounded:
        out.append("  warning: this answer cites no valid source - it may not come from the PRD")
    cited = {c.number for c in a.citations}
    if a.citations:
        out.append("Sources:")
        out += [f"  [S{c.number}] {location(c.chunk)}" for c in a.citations]
    if full:
        out += [f"  (S{n} not cited) {location(chunk)}"
                for n, chunk in enumerate(a.sources, start=1) if n not in cited]
    if a.invalid_citations:
        out.append("  warning: cites sources that don't exist: "
                   + ", ".join(f"[S{n}]" for n in a.invalid_citations))
    llm = f"{a.llm.model}, {a.llm.seconds:.1f}s" if a.llm else "LLM not called"
    out.append(f"  ({llm}, {len(a.sources)} sources shown)\n")
    return "\n".join(out) + "\n"


def format_cited_text(a: Answer) -> str:
    """Full text of every cited source, for checking an answer against the PRD."""
    if not a.citations:
        return "(the last answer cited no sources)\n"
    blocks = [f"[S{c.number}] {location(c.chunk)}\n{c.chunk['text']}" for c in a.citations]
    return "\n\n".join(blocks) + "\n"
