"""Retrieval evaluation: a fixed set of questions with known answer locations.

Changing chunking, embeddings or k changes what gets retrieved, and eyeballing
a few queries won't reveal regressions elsewhere. This set turns "retrieval
feels OK" into numbers we can compare before and after a change:

  hit@k  share of questions whose answer section is in the top k
  MRR    mean reciprocal rank: 1/rank of the first correct chunk, averaged
         (1.0 = always first, 0.5 = typically second, 0 = never found)

Run the reports:
    uv run python -m src.evaluation [retrieval] [--set demo|rental] [--store numpy|chroma] [--k N]
    uv run python -m src.evaluation answers [--set ...] [--k N]    # answers (needs Ollama)
    uv run python -m src.evaluation schema [--set ...]             # schema vs expected (needs Ollama)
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


# ---------------------------------------------------------------------------
# Second PRD: data/raw/Rental_Marketplace_App.pdf (a real scope-of-work doc)
# ---------------------------------------------------------------------------
# Expectations were written BEFORE running the system on these questions, so
# the set can't be fitted to its output. Retrieval cases all use the same
# a-priori bar (answer section in the top 4) instead of per-case ranks.
# Headings are where the text actually landed after extraction - including
# known extraction faults (e.g. "Future Vision" filed under Out of Scope).

_TOP4 = 4
OUT = "Explicitly Out of Scope (for now)"
PHASE2 = "Phase 2 Scope (once there's traction)"
PHASE3 = "Phase 3 Scope (established, established platform)"

RENTAL_CASES: list[EvalCase] = [
    EvalCase("How do users log in?", ("Auth:", "Infrastructure"), _TOP4),
    EvalCase("Which city launches first?", ("Go-to-market principle:",), _TOP4),
    EvalCase("What types of listings are supported?", ("Overview", "listing type"), _TOP4),
    EvalCase("What are the listing statuses?", ("Infrastructure", "New listing workflow:"), _TOP4),
    EvalCase("Which geocoding API is the recommended default?", ("Tenant search options:",), _TOP4),
    EvalCase("Can an Owner approve listings?", ("Roles & Access", "Admin", "New listing workflow:"), _TOP4),
    EvalCase("Can I sign in with email and password?", ("Auth:",), _TOP4),
    EvalCase("Can real estate agents list properties?", ("Brokers:",), _TOP4),        # synonym: agents ~ brokers
    EvalCase("Can a landlord also use the app as a tenant?", ("Roles & Access",), _TOP4),  # landlord ~ owner
    # Two-part comparison: one case per half, to see which half retrieval misses.
    EvalCase("How does the platform make money from homestays vs. long-term rentals?",
             ("Homestays & service apartments:",), _TOP4),
    EvalCase("How does the platform make money from homestays vs. long-term rentals?",
             ("Rental houses:",), _TOP4),
    EvalCase("What still needs to be decided before building?", ("To settle before building:",), _TOP4),
    EvalCase("Why is an address geocoded only once?", ("Flow:",), _TOP4),
    EvalCase("Will there be in-app chat at launch?", (PHASE3,), _TOP4),
    EvalCase("Is a map view part of the MVP?", (PHASE2,), _TOP4),
    EvalCase("How often are owners asked if a listing is still available?", (PHASE2,), _TOP4),
    EvalCase("Does the app collect monthly rent?", (OUT,), _TOP4),
    EvalCase("Are virtual tours supported?", (OUT,), _TOP4),
    EvalCase("Will it launch in several cities at once?", (OUT, "Go-to-market principle:"), _TOP4),
    EvalCase("What filters can tenants search by?", ("Tenant-facing", "listing type"), _TOP4),
    EvalCase("What are the long-term plans beyond housing?", (OUT,), _TOP4),
    EvalCase("What could be shared with future verticals?", (OUT,), _TOP4),
]

_NOT_MVP: Fact = ("not part of the mvp", "not in the mvp", "not included in the mvp", "not at launch",
                  "later phase", "phase 2", "phase 3", "not available at launch")

RENTAL_ANSWER_CASES: list[AnswerCase] = [
    AnswerCase("How do users log in?", ("otp",)),
    AnswerCase("Which city launches first?", ("tinsukia",)),
    AnswerCase("What types of listings are supported?", ("rental house", "homestay", "service apartment")),
    AnswerCase("What are the listing statuses?", ("draft", "pending", "live", ("rented", "expired"))),
    AnswerCase("Which geocoding API is the recommended default?", ("mapbox",)),
    AnswerCase("Can an Owner approve listings?", ("admin",)),
    AnswerCase("Can I sign in with email and password?", ("otp",)),
    AnswerCase("Can real estate agents list properties?", ("broker",)),
    AnswerCase("Can a landlord also use the app as a tenant?", (("yes", "both", "same person", "at once"),)),
    # Both halves must be answered: the fee model AND how rental-house deals differ.
    AnswerCase("How does the platform make money from homestays vs. long-term rentals?",
               ("brokerage", ("offline", "self-report", "hold fee", "harder to enforce"))),
    AnswerCase("What still needs to be decided before building?", (("trigger",),)),
    AnswerCase("Why is an address geocoded only once?", (("cost", "fast"),)),
    AnswerCase("Will there be in-app chat at launch?", (_NOT_MVP,)),
    AnswerCase("Is a map view part of the MVP?", (_NOT_MVP,)),
    AnswerCase("How often are owners asked if a listing is still available?", ("7 days",)),
    AnswerCase("Does the app collect monthly rent?", (_OUT_OF_SCOPE,)),
    AnswerCase("Are virtual tours supported?", (_OUT_OF_SCOPE,)),
    AnswerCase("Will it launch in several cities at once?", (("one city", "single city", "single-city", "tinsukia"),)),
    AnswerCase("What filters can tenants search by?", ("budget", "bhk", "furnished", "listing type")),
    AnswerCase("What are the long-term plans beyond housing?", (("job", "daily-wage", "local services"),)),
    AnswerCase("What could be shared with future verticals?", ("otp", "role", ("geocod", "location"))),
    # Traps: the topic is discussed, the specific fact isn't there.
    AnswerCase("What percentage is the brokerage fee?", expect_not_found=True),
    AnswerCase("Which database will the backend use?", expect_not_found=True),
    AnswerCase("When is the launch date?", expect_not_found=True),
    AnswerCase("How much does a featured listing cost?", expect_not_found=True),
]


@dataclass(frozen=True)
class EvalSet:
    pdf: str
    retrieval: list[EvalCase]
    answers: list[AnswerCase]
    expected_schema: str | None  # path to a hand-written schema, if there is one


EVAL_SETS: dict[str, EvalSet] = {
    "demo": EvalSet("data/raw/demo_prd.pdf", DEMO_CASES, DEMO_ANSWER_CASES, "tests/fixtures/demo_schema.json"),
    "rental": EvalSet("data/raw/Rental_Marketplace_App.pdf", RENTAL_CASES, RENTAL_ANSWER_CASES, None),
}


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from src.indexing import build_chroma_index, build_index

    parser = argparse.ArgumentParser(description="Run an evaluation set.")
    parser.add_argument("kind", nargs="?", choices=["retrieval", "answers", "schema"], default="retrieval")
    parser.add_argument("--set", dest="name", choices=sorted(EVAL_SETS), default="demo")
    parser.add_argument("--store", choices=["numpy", "chroma"], default="numpy")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    args = parser.parse_args()

    es = EVAL_SETS[args.name]
    store = {"numpy": build_index, "chroma": build_chroma_index}[args.store](es.pdf)
    print(f"set: {args.name}   store: {args.store}   k: {args.k}")
    if args.kind == "answers":
        print(answer_report(evaluate_answers(store, es.answers, args.k)))
    elif args.kind == "schema":
        from src.schema import Schema
        from src.schema_compare import compare_schemas, comparison_report
        from src.schema_extraction import extract_schema

        x = extract_schema(store)
        print(f"section: {x.section!r}   valid: {x.ok}   attempts: {len(x.attempts)}   errors: {x.report.errors}")
        if es.expected_schema and x.schema is not None:
            expected = Schema.model_validate_json(Path(es.expected_schema).read_text(encoding="utf-8"))
            print(comparison_report(compare_schemas(expected, x.schema)))
    else:
        print(report(evaluate(store, es.retrieval, args.k), args.k))
