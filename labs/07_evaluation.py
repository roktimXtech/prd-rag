"""Lab 07 - Measuring quality, and structured output (schema extraction).

    uv run python labs/07_evaluation.py [--set demo|rental] [--live-schema]
    (steps 1-2 and 4 need no LLM; step 3 needs Ollama, --live-schema takes ~1 minute)

You'll see: why "it looked right on the questions I tried" isn't enough; how
retrieval and answers are scored against questions with known answers; and how
the schema feature forces the LLM to return checkable JSON instead of prose.
"""

import copy
import json
from pathlib import Path

import _common as c

from src.evaluation import EVAL_SETS, answer_report, evaluate, evaluate_answers, hit_at, mrr, report
from src.indexing import build_index
from src.retrieval import retrieve
from src.schema import Schema, llm_json_schema
from src.schema_compare import compare_schemas, comparison_report
from src.schema_extraction import find_data_section, section_chunks
from src.schema_validation import parse_schema

GOLD = Path("tests/fixtures/demo_schema.json")


def main() -> None:
    p = c.parser(__doc__, pdf=False)
    p.add_argument("--set", dest="name", choices=sorted(EVAL_SETS), default="demo")
    p.add_argument("--live-schema", action="store_true", help="also run real schema extraction (~1 min)")
    args = p.parse_args()
    es = EVAL_SETS[args.name]
    pdf = c.check_pdf(es.pdf)
    store = build_index(pdf)
    c.title(f"Lab 07: evaluation + structured output   (set: {args.name}, {pdf})")

    # 1 ------------------------------------------------------------------
    c.step(1, "Retrieval, scored against questions with known answers",
           "An EVALUATION SET is a list of questions where we wrote down in advance which "
           "section holds the answer. hit@k = share of questions whose answer section is in the "
           "top k results. MRR rewards ranking it high (1.0 = always first, 0.5 = usually second).")
    results = evaluate(store, es.retrieval)
    print(report(results))

    # 2 ------------------------------------------------------------------
    c.step(2, "Reading one result closely",
           "A score only tells you something is wrong. To fix it, look at what was retrieved "
           "instead, and decide which stage is to blame: extraction, chunking, or retrieval.")
    worst = min(results, key=lambda r: (r.rank is not None, -(r.rank or 0)))
    c.show(f"question : {worst.case.question}")
    c.show(f"expected : {worst.case.expected}")
    c.show(f"found at : {'rank ' + str(worst.rank) if worst.rank else 'not in the top 4'}")
    for rank, r in enumerate(retrieve(store, worst.case.question, 4), 1):
        c.show(f"{rank}. {r['score']:.3f}  {' > '.join(r['chunk']['heading_path'][-1:])}", indent=8)
    c.show(f"\nhit@1 {hit_at(results, 1):.0%}   hit@4 {hit_at(results, 4):.0%}   MRR {mrr(results):.3f}")

    # 3 ------------------------------------------------------------------
    c.step(3, "Answers, scored by facts (needs the LLM)",
           "Each answer must contain known facts (e.g. '3 times'), cite a real source, and the "
           "'trap' questions - whose answer is NOT in the document - must be declined. A model "
           "that answers a trap is hallucinating.")
    problem = c.llm_available()
    if problem:
        c.show(f"skipped: {problem}")
    else:
        sample = [case for case in es.answers if not case.expect_not_found][:4] + \
                 [case for case in es.answers if case.expect_not_found][:2]
        print(answer_report(evaluate_answers(store, sample)))
        c.note(f"That was a 6-question sample. Full run: uv run python -m src.evaluation answers --set {args.name}")

    # 4 ------------------------------------------------------------------
    c.step(4, "Structured output: making the LLM return checkable data",
           "For the database schema, prose is useless - code needs data. So the LLM is given a "
           "JSON SCHEMA (the exact shape allowed) and Ollama only lets it produce JSON of that "
           "shape. The shape is guaranteed; whether the CONTENT is right still has to be checked.")
    section = find_data_section(store)
    chunks = section_chunks(store, section)
    shape = llm_json_schema()
    c.show(f"data section found by retrieval : {section!r} ({len(chunks)} chunks, all of them sent)")
    c.show(f"required keys per field         : {shape['$defs']['SchemaField']['required']}")
    if len(chunks) == len(store):
        c.note("The 'data section' is the document's top-level title, so EVERY chunk was selected: "
               "this document has no separate data-model section, and schema extraction would "
               "work from the whole text. A known limit of find_data_section().")
    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    broken = copy.deepcopy(gold)
    broken["tables"][0]["fields"][0]["primary_key"] = False          # User loses its key
    broken["tables"][3]["relationships"][1]["references_table"] = "Templates"  # typo'd table
    c.show("\nvalidating a deliberately broken schema (what the repair step would send back):")
    for err in parse_schema(json.dumps(broken)).errors:
        c.show(f"- {err}", indent=8)
    c.show("\nscoring it against the hand-written expected schema (demo PRD):")
    c.show(comparison_report(compare_schemas(Schema.model_validate(gold), Schema.model_validate(broken))), indent=8)

    if args.live_schema:
        from src.schema_extraction import extract_schema

        if problem:
            c.show(f"\n--live-schema skipped: {problem}")
        else:
            c.show("\nlive extraction with the real model (about a minute):")
            x = extract_schema(store)
            c.show(f"valid: {x.ok}  attempts: {len(x.attempts)}  errors: {x.report.errors}", indent=8)
            if x.schema and es.expected_schema:
                expected = Schema.model_validate_json(Path(es.expected_schema).read_text(encoding="utf-8"))
                c.show(comparison_report(compare_schemas(expected, x.schema)), indent=8)

    # wrap-up ------------------------------------------------------------
    c.title("Wrap-up: tracing a bad answer, stage by stage (see labs/README.md)")
    for line in [
        "1. Extraction  - is the text in the blocks at all, under the right heading? (Lab 02)",
        "2. Chunking    - is it in one sensible chunk, or split/merged/mislabelled? (Lab 03)",
        "3. Retrieval   - is that chunk in the top k for this question? (Lab 05, --retrieval-only)",
        "4. Prompt      - did the model actually receive it, numbered and labelled? (Lab 06, step 1)",
        "5. Model       - it had the right text and still got it wrong: a model limitation. (Lab 06)",
    ]:
        c.show(line, indent=2)


if __name__ == "__main__":
    main()
