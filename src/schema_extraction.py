"""Schema extraction: the PRD's data requirements -> a database schema (raw JSON).

Different from Q&A in two ways:

1. Completeness over relevance. Q&A needs the few most relevant chunks; a
   schema needs EVERY field. Top-k could silently drop a table (or the second
   half of a table split across chunks). So retrieval is only used to FIND the
   data section; then every chunk under it is included.

2. Constrained output. The reply must be JSON in the Schema shape, so the
   Schema's JSON Schema is passed as Ollama's `format`: generation can't
   produce broken JSON or invented keys. It CAN still produce a wrong schema
   (missed keys/relationships), which is why the prompt spells out the rules
   and Task 3 validates the meaning.
"""

import logging
from collections import defaultdict
from dataclasses import dataclass

from src.chunking import Chunk
from src.llm import DEFAULT_MODEL, LLMResponse, chat
from src.prompt import format_source
from src.retrieval import retrieve
from src.schema import Schema, llm_json_schema
from src.schema_validation import ValidationReport, parse_schema
from src.vector_store import VectorStore

logger = logging.getLogger(__name__)

# Phrased like the thing we're looking for, not like a question: it should
# land near field lists and entity descriptions, whatever the PRD calls them.
DATA_SECTION_QUERY = "data model: entities, fields and their types"
LOCATE_K = 5

# A full schema with descriptions is ~2-3k tokens of JSON: far more than a Q&A
# answer, and slower to generate (~20 tokens/s for a 7B model on a laptop).
SCHEMA_MAX_TOKENS = 4096
SCHEMA_TIMEOUT_S = 600.0

SCHEMA_SYSTEM_PROMPT = """You convert the data requirements of a product requirements document (PRD) into a database schema, returned as JSON that matches the given JSON schema.

Rules:
1. Create one table per entity whose fields the sources describe. Use the entity name exactly as written in the PRD (e.g. a subsection "5.4 NotificationLog" -> table "NotificationLog"). Set source_section to that subsection heading.
2. Create one field per field the PRD lists for that entity, with the field name exactly as written. Copy the PRD's description into description. Do not add, rename or drop fields.
3. Map the PRD's types to these generic types: UUID/GUID -> uuid; String/Varchar -> string; Text -> text; Integer/Int -> integer; Decimal/Float/Money -> decimal; Boolean/Bool -> boolean; Timestamp/DateTime -> timestamp; Date -> date; JSON/Object -> json.
4. A type written as Enum(a, b, c) becomes type "enum" with enum_values ["a", "b", "c"], exactly as listed and in the same order.
5. primary_key: true for the field described as the unique identifier of the record (usually "id"), false for all other fields.
6. Relationships: when a field is described as a reference to, link to, foreign key to, or "belongs to" another entity, add a relationship {"field": <that field>, "references_table": <that entity's table name>, "references_field": "id"}. Only reference tables that you are creating.
7. nullable: true ONLY if the PRD says the field is nullable, optional or may be empty; otherwise false.
8. Only use the sources. Do not invent tables, fields, types or relationships the PRD does not describe.
9. In assumptions, list every rule you applied that the PRD does not state outright (for example, that fields are NOT NULL by default, or that "Unique identifier" means primary key)."""


@dataclass(frozen=True)
class SchemaDraft:
    """The raw model output plus what produced it (parsed/validated in Task 3)."""
    section: str              # the top-level PRD section used, e.g. "5. Data Requirements"
    sources: list[Chunk]      # every chunk given to the model, in document order
    raw_json: str             # the model's reply
    llm: LLMResponse


def find_data_section(store: VectorStore, query: str = DATA_SECTION_QUERY, k: int = LOCATE_K) -> str:
    """The top-level section that holds the data requirements, found by retrieval.

    Each of the top-k hits votes for its top-level heading with its score, so
    one stray match elsewhere can't outvote a section that holds most hits.
    Works whatever the PRD calls it ("Data Requirements", "Data Model", ...).
    """
    votes: dict[str, float] = defaultdict(float)
    for r in retrieve(store, query, k):
        path = r["chunk"]["heading_path"]
        if path:
            votes[path[0]] += max(r["score"], 0.0)
    if not votes:
        raise ValueError("couldn't locate a data requirements section (no headed chunks retrieved)")
    section = max(votes, key=votes.get)
    logger.info("Data section: %r (votes: %s)", section, {s: round(v, 3) for s, v in votes.items()})
    return section


def section_chunks(store: VectorStore, section: str) -> list[Chunk]:
    """Every chunk under a top-level section, in document order - not just top-k."""
    chunks = [c for c in store.all_chunks() if c["heading_path"][:1] == [section]]
    if not chunks:
        raise ValueError(f"no chunks under section {section!r}")
    return chunks


def build_schema_messages(chunks: list[Chunk]) -> list[dict[str, str]]:
    """System rules + every data-section chunk as a numbered source.

    format_source() also rewrites tables as labelled records
    ("Field: status; Type: Enum(queued, ...); Description: ..."), the format
    that fixed the 7B model's column misreading in Epic 5.
    """
    context = "\n\n".join(format_source(i, c) for i, c in enumerate(chunks, start=1))
    user = (
        f"<context>\n{context}\n</context>\n\n"
        "Produce the database schema for every entity described above, following the rules. "
        "Include every field of every entity."
    )
    return [{"role": "system", "content": SCHEMA_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def generate_schema_json(
    store: VectorStore,
    section: str | None = None,
    model: str = DEFAULT_MODEL,
) -> SchemaDraft:
    """Ask the LLM for the schema of the PRD's data section (raw JSON, unvalidated).

    section: override the auto-detected top-level section (exact heading text).
    """
    section = section or find_data_section(store)
    chunks = section_chunks(store, section)
    reply = _schema_chat(build_schema_messages(chunks), model)
    return SchemaDraft(section=section, sources=chunks, raw_json=reply.text, llm=reply)


def _schema_chat(messages: list[dict[str, str]], model: str) -> LLMResponse:
    """One constrained, long-output call (shared by first attempt and repair)."""
    return chat(messages, model=model, format=llm_json_schema(),
                max_tokens=SCHEMA_MAX_TOKENS, timeout=SCHEMA_TIMEOUT_S)


# ---------------------------------------------------------------------------
# Validate + one repair attempt (Task 3)
# ---------------------------------------------------------------------------

REPAIR_PROMPT = """Your JSON schema has these problems:
{errors}

Return the complete corrected JSON schema - every table and every field - fixing these problems. Keep everything that was correct unchanged, and use only the sources."""

DEFAULT_MAX_REPAIRS = 1


@dataclass(frozen=True)
class Attempt:
    raw_json: str
    report: ValidationReport
    llm: LLMResponse


@dataclass(frozen=True)
class SchemaExtraction:
    section: str
    sources: list[Chunk]
    attempts: list[Attempt]  # first try, then any repairs; the last one is the result

    @property
    def report(self) -> ValidationReport:
        return self.attempts[-1].report

    @property
    def schema(self) -> Schema | None:
        return self.report.schema

    @property
    def ok(self) -> bool:
        return self.report.ok

    @property
    def repaired(self) -> bool:
        """Failed validation at first, then passed after a repair."""
        return self.ok and len(self.attempts) > 1


def repair_messages(messages: list[dict[str, str]], raw_json: str, errors: list[str]) -> list[dict[str, str]]:
    """The original conversation + the model's own answer + what's wrong with it.

    Showing the model its previous JSON as an assistant turn lets it make
    targeted fixes instead of starting over (and re-making other mistakes).
    """
    listed = "\n".join(f"- {e}" for e in errors)
    return [*messages,
            {"role": "assistant", "content": raw_json},
            {"role": "user", "content": REPAIR_PROMPT.format(errors=listed)}]


def extract_schema(
    store: VectorStore,
    section: str | None = None,
    model: str = DEFAULT_MODEL,
    max_repairs: int = DEFAULT_MAX_REPAIRS,
) -> SchemaExtraction:
    """Generate the schema, validate it, and on errors ask the model to repair it.

    Repairs are capped (default: one): each costs a full generation (~70 s),
    and a model that can't fix a problem once rarely fixes it on a third try.
    The result says whether it is ok; it doesn't raise on a bad schema, so the
    caller can show the errors.
    """
    section = section or find_data_section(store)
    chunks = section_chunks(store, section)
    messages = build_schema_messages(chunks)

    reply = _schema_chat(messages, model)
    attempts = [Attempt(reply.text, parse_schema(reply.text), reply)]

    while not attempts[-1].report.ok and len(attempts) <= max_repairs:
        if attempts[-1].llm.done_reason == "length":
            # Cut off at max_tokens: a repair must rewrite the whole schema
            # and would be cut off at the same place. Report instead.
            logger.warning("Schema output was cut off at %d tokens; not attempting repair. "
                           "Raise SCHEMA_MAX_TOKENS.", SCHEMA_MAX_TOKENS)
            break
        errors = attempts[-1].report.errors
        logger.info("Schema has %d error(s); attempting repair %d: %s", len(errors), len(attempts), errors)
        reply = _schema_chat(repair_messages(messages, attempts[-1].raw_json, errors), model)
        attempts.append(Attempt(reply.text, parse_schema(reply.text), reply))

    if attempts[-1].report.ok:
        logger.info("Schema valid after %d attempt(s)", len(attempts))
    else:
        logger.warning("Schema still invalid after %d attempt(s): %s", len(attempts), attempts[-1].report.errors)
    return SchemaExtraction(section=section, sources=chunks, attempts=attempts)
