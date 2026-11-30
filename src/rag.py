"""The full RAG pipeline: question -> retrieve -> prompt -> LLM -> cited answer.

    retrieve()       top-k chunks for the question          (Epic 4)
    build_prompt()   chunks as numbered sources + rules      (Epic 5, Task 1)
    chat()           the local LLM writes the answer         (Epic 5, Task 2)
    citations        "[S2]" in the reply -> the actual chunk (section, pages)

The citation step is what makes an answer checkable: a reader can jump from
"[S2]" to "4.4 Delivery Tracking, page 2" and verify the claim in the PRD.

Guardrails in code (the prompt asks; code enforces what it can check):
  - no sources retrieved      -> NOT_FOUND without calling the LLM at all
  - model says only NOT_FOUND -> normalised to exactly NOT_FOUND, no citations
                                 (a bare non-answer must not look evidence-backed)
  - NOT_FOUND + explanation   -> kept as written, with its citations ("hedged"):
                                 "...specify this. [S1] mentions phone + OTP..."
                                 is useful even though the model declined
  - made-up [Sn] numbers      -> reported in invalid_citations
  - answer with no citations  -> grounded == False, so the UI can warn
"""

import re
from dataclasses import dataclass

from src.chunking import Chunk
from src.llm import DEFAULT_MODEL, LLMResponse, chat
from src.prompt import NOT_FOUND, build_prompt
from src.retrieval import DEFAULT_K, retrieve
from src.vector_store import SearchResult, VectorStore

CITATION_PATTERN = re.compile(r"\[S(\d+)\]")


@dataclass(frozen=True)
class Citation:
    number: int   # the n in [Sn]
    chunk: Chunk


@dataclass(frozen=True)
class Answer:
    question: str
    text: str                       # the reply (exactly NOT_FOUND if not found; raw reply in llm.text)
    sources: list[Chunk]            # what the model was shown: sources[i] is [S{i+1}]
    citations: list[Citation]       # sources it actually cited, in order of first mention
    invalid_citations: list[int]    # [Sn] numbers that don't exist: a made-up citation
    retrieved: list[SearchResult]   # retrieval results, with scores (for debugging)
    llm: LLMResponse | None         # None when the LLM wasn't called (nothing retrieved)

    @property
    def not_found(self) -> bool:
        """Did the model say the PRD doesn't answer this?

        Checks how the reply STARTS, not exact equality: in practice the model
        often appends citations ("The PRD does not specify this. [S1][S2]").
        """
        return is_not_found(self.text)

    @property
    def hedged(self) -> bool:
        """Declined, but explained what the sources DO say (with citations)."""
        return self.not_found and self.text.strip() != NOT_FOUND

    @property
    def grounded(self) -> bool:
        """Answered AND backed by at least one real citation, with no invented ones.

        Not a proof of correctness (Task 3 saw a cited wrong answer), but an
        uncited answer has nothing a reader can check, so it deserves a warning.
        """
        return not self.not_found and bool(self.citations) and not self.invalid_citations


def is_not_found(text: str) -> bool:
    """Does the reply START with the not-found sentence?

    Not exact equality: qwen2.5:7b often appends citations to it
    ("The PRD does not specify this. [S1][S2]").
    """
    return text.strip().lower().startswith(NOT_FOUND.lower().rstrip("."))


def answer(
    store: VectorStore,
    question: str,
    k: int = DEFAULT_K,
    model: str = DEFAULT_MODEL,
) -> Answer:
    """Answer a question about the PRD from its retrieved chunks."""
    results = retrieve(store, question, k)
    if not results:
        # Nothing to ground an answer in: don't give the model a chance to
        # answer from its own training data.
        return Answer(question.strip(), NOT_FOUND, [], [], [], [], None)

    prompt = build_prompt(question, results)
    reply = chat(prompt.messages, model=model)

    if is_not_found(reply.text) and not _explanation_after_not_found(reply.text):
        # Bare decline, maybe with stray "[S1][S2]": normalise, so a non-answer
        # isn't displayed with a list of "supporting" sources.
        text, citations, invalid = NOT_FOUND, [], []
    else:
        # An answer - or a decline that explains what the sources do cover.
        # Found in Epic 5 evaluation on a second PRD: qwen2.5:7b often opens
        # with the NOT_FOUND sentence and then explains; discarding that text
        # (as the first version of this guardrail did) hid useful information.
        text = reply.text
        citations, invalid = parse_citations(text, prompt.sources)

    return Answer(
        question=question.strip(),
        text=text,
        sources=prompt.sources,
        citations=citations,
        invalid_citations=invalid,
        retrieved=results,
        llm=reply,
    )


def _explanation_after_not_found(text: str) -> str:
    """What follows the NOT_FOUND sentence, minus citation markers and punctuation."""
    rest = text.strip()[len(NOT_FOUND):]
    return CITATION_PATTERN.sub("", rest).strip(" .,;:-\n")


def parse_citations(text: str, sources: list[Chunk]) -> tuple[list[Citation], list[int]]:
    """Find [Sn] markers in text: valid ones -> Citations, out-of-range -> invalid list.

    Each source is listed once, in order of first mention, however often it's
    cited. A number with no matching source ([S7] when only 4 were given)
    means the model invented a citation - worth surfacing, not hiding.
    """
    citations: list[Citation] = []
    invalid: list[int] = []
    seen: set[int] = set()
    for match in CITATION_PATTERN.finditer(text):
        n = int(match.group(1))
        if n in seen:
            continue
        seen.add(n)
        if 1 <= n <= len(sources):
            citations.append(Citation(n, sources[n - 1]))
        else:
            invalid.append(n)
    return citations, invalid
