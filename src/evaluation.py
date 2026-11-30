"""Retrieval evaluation: a fixed set of questions with known answer locations.

Changing chunking, embeddings or k changes what gets retrieved, and eyeballing
a few queries won't reveal regressions elsewhere. This set turns "retrieval
feels OK" into numbers we can compare before and after a change:

  hit@k  share of questions whose answer section is in the top k
  MRR    mean reciprocal rank: 1/rank of the first correct chunk, averaged
         (1.0 = always first, 0.5 = typically second, 0 = never found)

Run the report:  uv run python -m src.evaluation [numpy|chroma]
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


if __name__ == "__main__":
    import sys

    from src.indexing import build_chroma_index, build_index

    backend = sys.argv[1] if len(sys.argv) > 1 else "numpy"
    build = {"numpy": build_index, "chroma": build_chroma_index}[backend]
    print(f"store: {backend}")
    print(report(evaluate(build("data/raw/demo_prd.pdf"), DEMO_CASES)))
