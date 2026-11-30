"""Retrieval evaluation: a fixed set of questions with known answer locations.

Changing chunking, embeddings or k changes what gets retrieved, and eyeballing
a few queries won't reveal regressions elsewhere. This set turns "retrieval
feels OK" into numbers we can compare before and after a change:

  hit@k  share of questions whose answer section is in the top k
  MRR    mean reciprocal rank: 1/rank of the first correct chunk, averaged
         (1.0 = always first, 0.5 = typically second, 0 = never found)

Run the reports:
    uv run python -m src.evaluation [numpy|chroma]     # retrieval (no LLM)
    uv run python -m src.evaluation answers            # answers (needs Ollama)
    uv run python -m src.evaluation schema             # schema vs expected (needs Ollama)
"""

from dataclasses import dataclass

from src.retrieval import DEFAULT_K, retrieve
from src.vector_store import VectorStore


@dataclass(frozen=True)
class EvalCase:
    question: str
    expected: tuple[str, ...]  # any of these headings (last heading_path entry) counts
    max_rank: int = 1          # the rank we require it to reach in tests


# Answerable questions about the demo PRD (data/raw/demo_prd.pdf), from the
# Epic 4 manual retrieval test. Unanswerable ones belong to Epic 5's guardrails.
DEMO_CASES: list[EvalCase] = [
    EvalCase("What channels are supported?", ("4.3 User Preferences", "1. Overview")),
    EvalCase("What's the uptime requirement?", ("6. Non-Functional Requirements",)),
    EvalCase("Can users unsubscribe from SMS?", ("4.3 User Preferences",)),
    EvalCase("Is personal data protected?", ("6. Non-Functional Requirements",)),
    # Yes/No grids embed weakly; the table ranks 2nd behind prose (known, accepted).
    EvalCase("Can a Developer view delivery logs?", ("3.1 Role Permissions",), max_rank=2),
    EvalCase("What type is attempt_count?", ("5.4 NotificationLog",)),
    EvalCase("What do I need to build to send an email?", ("4.1 Notification Sending",)),
    # Vague: since bullets became their own chunks, the Goals bullet "provide
    # retry on failure" (purely about retries) edges out 4.4, which holds the
    # mechanism. Both are relevant; 4.4 must stay in the top 2.
    EvalCase("how do retries work?", ("4.4 Delivery Tracking",), max_rank=2),
    EvalCase("How many times is a failed notification retried?", ("4.4 Delivery Tracking",)),
    EvalCase("templates?", ("4.2 Notification Templates", "5.3 Template")),
    EvalCase("Is there an in-app inbox?", ("7. Out of Scope",)),
    EvalCase("What happens when a notification fails to send?", ("4.4 Delivery Tracking",)),
    EvalCase("Which fields does a template have?", ("5.3 Template",)),
    EvalCase("What data is stored about a user?", ("5.1 User",)),
    EvalCase("What is the peak load requirement?", ("6. Non-Functional Requirements",)),
    EvalCase("Who can manage templates?", ("3.1 Role Permissions", "4.2 Notification Templates")),
]


@dataclass(frozen=True)
class CaseResult:
    case: EvalCase
    rank: int | None  # 1-based rank of the first correct chunk; None = not in top k
    top_score: float

    @property
    def passed(self) -> bool:
        return self.rank is not None and self.rank <= self.case.max_rank


def evaluate(store: VectorStore, cases: list[EvalCase], k: int = DEFAULT_K) -> list[CaseResult]:
    results = []
    for case in cases:
        hits = retrieve(store, case.question, k)
        rank = next(
            (i for i, r in enumerate(hits, start=1) if r["chunk"]["heading_path"][-1:] and
             r["chunk"]["heading_path"][-1] in case.expected),
            None,
        )
        results.append(CaseResult(case, rank, hits[0]["score"] if hits else 0.0))
    return results


def hit_at(results: list[CaseResult], k: int) -> float:
    return sum(r.rank is not None and r.rank <= k for r in results) / len(results)


def mrr(results: list[CaseResult]) -> float:
    return sum(1 / r.rank for r in results if r.rank) / len(results)


def report(results: list[CaseResult], k: int = DEFAULT_K) -> str:
    lines = []
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        rank = f"#{r.rank}" if r.rank else f">{k}"
        lines.append(f"{mark}  {rank:>3}  (need <= #{r.case.max_rank})  {r.top_score:.3f}  {r.case.question}")
    lines.append(
        f"\nhit@1 {hit_at(results, 1):.0%}   hit@{k} {hit_at(results, k):.0%}   "
        f"MRR {mrr(results):.3f}   passed {sum(r.passed for r in results)}/{len(results)}"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Answer evaluation (Epic 5): does the LLM's answer contain the right facts,
# cite real sources, and say "not found" exactly when it should?
# ---------------------------------------------------------------------------

Fact = str | tuple[str, ...]  # a phrase, or alternatives where any one counts

_OUT_OF_SCOPE: Fact = ("out of scope", "not included", "excluded", "not part of", "not in this version")


@dataclass(frozen=True)
class AnswerCase:
    question: str
    must_include: tuple[Fact, ...] = ()  # case-insensitive substrings
    expect_not_found: bool = False        # True: the PRD doesn't answer this


DEMO_ANSWER_CASES: list[AnswerCase] = [
    AnswerCase("Which fields does a template have?",
               ("id", "name", "channel", "subject", "body", "version")),
    AnswerCase("How many times is a failed notification retried?",
               (("3 times", "three times", "up to 3"),)),
    AnswerCase("What backoff strategy is used for retries?", ("exponential",)),
    AnswerCase("Can a Developer view delivery logs?", ("yes",)),
    AnswerCase("What type is attempt_count?", ("integer",)),
    AnswerCase("What's the uptime requirement?", ("99.9%",)),
    AnswerCase("What is the peak load requirement?", ("500",)),
    AnswerCase("Is personal data protected?", ("encrypt",)),
    AnswerCase("Who can manage templates?", ("admin",)),
    AnswerCase("Which channels does NotifyHub support?", ("email", "sms", "push")),
    # Out of scope IS an answer: the model should say so, not "not found".
    AnswerCase("Will there be a notification center in the app?", (_OUT_OF_SCOPE,)),
    AnswerCase("Can push notifications include images or video?", (_OUT_OF_SCOPE,)),
    AnswerCase("Can third parties subscribe to delivery events with webhooks?", (_OUT_OF_SCOPE,)),
    # KNOWN FAILURE (qwen2.5:7b): needs "inbox" ~ "notification center UI";
    # the model can't bridge the synonym. Kept to measure other models.
    AnswerCase("Is there an in-app inbox?", (_OUT_OF_SCOPE,)),
    AnswerCase("What's the pricing?", expect_not_found=True),
    AnswerCase("Which cloud provider is used?", expect_not_found=True),
    AnswerCase("Who is the product manager for NotifyHub?", expect_not_found=True),
    AnswerCase("What is the maximum length of an SMS message?", expect_not_found=True),
]


@dataclass(frozen=True)
class AnswerResult:
    case: AnswerCase
    text: str
    not_found: bool
    missing: tuple[Fact, ...]   # facts the answer lacked
    cited: int                  # valid citations
    invalid_citations: tuple[int, ...]

    @property
    def passed(self) -> bool:
        if self.case.expect_not_found:
            return self.not_found
        return (not self.not_found and not self.missing
                and self.cited > 0 and not self.invalid_citations)

    @property
    def problem(self) -> str:
        """Short reason for a failure ("" when passed)."""
        if self.passed:
            return ""
        if self.case.expect_not_found:
            return "answered instead of NOT_FOUND (possible hallucination)"
        if self.not_found:
            return "said NOT_FOUND but the PRD answers this"
        if self.missing:
            return "missing: " + ", ".join(f if isinstance(f, str) else "/".join(f) for f in self.missing)
        if self.invalid_citations:
            return "invalid citations: " + ", ".join(f"[S{n}]" for n in self.invalid_citations)
        return "no citations"


def _has(text: str, fact: Fact) -> bool:
    options = (fact,) if isinstance(fact, str) else fact
    return any(o.lower() in text.lower() for o in options)


def evaluate_answers(store: VectorStore, cases: list[AnswerCase], k: int = DEFAULT_K, **answer_kwargs) -> list[AnswerResult]:
    from src.rag import answer  # imported here: retrieval-only evaluation needs no LLM

    results = []
    for case in cases:
        a = answer(store, case.question, k, **answer_kwargs)
        results.append(AnswerResult(
            case=case,
            text=a.text,
            not_found=a.not_found,
            missing=tuple(f for f in case.must_include if not _has(a.text, f)),
            cited=len(a.citations),
            invalid_citations=tuple(a.invalid_citations),
        ))
    return results


def answer_report(results: list[AnswerResult]) -> str:
    lines = []
    for r in results:
        kind = "not-found" if r.case.expect_not_found else "answer   "
        lines.append(f"{'PASS' if r.passed else 'FAIL'}  {kind}  {r.case.question}")
        if not r.passed:
            lines.append(f"        {r.problem}")
            lines.append(f"        got: {r.text[:140]}")
    answerable = [r for r in results if not r.case.expect_not_found]
    unanswerable = [r for r in results if r.case.expect_not_found]
    lines.append(
        f"\nanswerable {sum(r.passed for r in answerable)}/{len(answerable)}   "
        f"not-found {sum(r.passed for r in unanswerable)}/{len(unanswerable)}   "
        f"total {sum(r.passed for r in results)}/{len(results)}"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    from src.indexing import build_chroma_index, build_index

    args = sys.argv[1:]
    backend = next((a for a in args if a in ("numpy", "chroma")), "numpy")
    store = {"numpy": build_index, "chroma": build_chroma_index}[backend]("data/raw/demo_prd.pdf")
    if "answers" in args:
        print(answer_report(evaluate_answers(store, DEMO_ANSWER_CASES)))
    elif "schema" in args:
        from pathlib import Path

        from src.schema import Schema
        from src.schema_compare import compare_schemas, comparison_report
        from src.schema_extraction import extract_schema

        expected = Schema.model_validate_json(Path("tests/fixtures/demo_schema.json").read_text(encoding="utf-8"))
        x = extract_schema(store)
        print(f"valid: {x.ok}   attempts: {len(x.attempts)}   errors: {x.report.errors}")
        if x.schema is not None:
            print(comparison_report(compare_schemas(expected, x.schema)))
    else:
        print(f"store: {backend}")
        print(report(evaluate(store, DEMO_CASES)))
