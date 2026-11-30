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
from src.schema import llm_json_schema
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
    reply = chat(
        build_schema_messages(chunks),
        model=model,
        format=llm_json_schema(),
        max_tokens=SCHEMA_MAX_TOKENS,
        timeout=SCHEMA_TIMEOUT_S,
    )
    return SchemaDraft(section=section, sources=chunks, raw_json=reply.text, llm=reply)
