"""Tests for the target schema models (Epic 6).

Run with:  uv run pytest tests/test_schema.py -v
"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

GOLD_PATH = Path(__file__).parent / "fixtures" / "demo_schema.json"


@pytest.fixture(scope="module")
def gold():
    from src.schema import Schema

    return Schema.model_validate_json(GOLD_PATH.read_text(encoding="utf-8"))


def _field(**kw):
    return {"name": "x", "type": "string", **kw}


def _schema(fields=None, relationships=None, **extra):
    return {
        "tables": [{"name": "T", "source_section": "5.1 T",
                    "fields": fields if fields is not None else [_field(name="id", type="uuid", primary_key=True)],
                    "relationships": relationships or []}],
        **extra,
    }


# ---------------------------------------------------------------------------
# Epic 6, Task 1: target schema design
# ---------------------------------------------------------------------------


@pytest.mark.e6task1
def test_expected_demo_schema_is_valid_and_complete(gold):
    assert [t.name for t in gold.tables] == ["User", "NotificationPreference", "Template", "NotificationLog"]
    assert sum(len(t.fields) for t in gold.tables) == 22
    log = gold.table("NotificationLog")
    assert [(r.field, r.references_table, r.references_field) for r in log.relationships] == [
        ("user_id", "User", "id"), ("template_id", "Template", "id"),
    ]
    status = next(f for f in log.fields if f.name == "status")
    assert status.enum_values == ["queued", "sent", "delivered", "failed", "skipped"]


@pytest.mark.e6task1
def test_expected_schema_marks_only_template_subject_nullable(gold):
    nullable = [(t.name, f.name) for t in gold.tables for f in t.fields if f.nullable]
    assert nullable == [("Template", "subject")]


@pytest.mark.e6task1
def test_expected_schema_has_one_primary_key_per_table(gold):
    for t in gold.tables:
        assert [f.name for f in t.fields if f.primary_key] == ["id"], t.name


@pytest.mark.e6task1
def test_defaults_for_optional_keys():
    from src.schema import Relationship, SchemaField

    f = SchemaField(name="email", type="string")
    assert (f.nullable, f.primary_key, f.enum_values, f.description) == (False, False, [], "")
    assert Relationship(field="user_id", references_table="User").references_field == "id"


@pytest.mark.e6task1
def test_round_trip_through_json_is_lossless(gold):
    from src.schema import Schema

    assert Schema.model_validate_json(gold.model_dump_json()) == gold


@pytest.mark.e6task1
def test_table_lookup(gold):
    assert gold.table("Template").source_section == "5.3 Template"
    assert gold.table("Nope") is None


@pytest.mark.e6task1
@pytest.mark.parametrize("bad,why", [
    (_schema(fields=[_field(type="varchar")]), "unknown type"),
    (_schema(fields=[_field(name="User Table")]), "space in name"),
    (_schema(fields=[_field(name="phone-number")]), "dash in name"),
    (_schema(fields=[_field(name="1st")]), "leading digit"),
    (_schema(fields=[_field(type="enum")]), "enum without values"),
    (_schema(fields=[_field(type="string", enum_values=["a"])]), "values on non-enum"),
    (_schema(fields=[_field(colour="red")]), "invented key on field"),
    (_schema(confidence=0.9), "invented key on schema"),
    (_schema(fields=[]), "table with no fields"),
    ({"tables": []}, "no tables"),
    (_schema(relationships=[{"field": "user_id"}]), "relationship without target"),
])
def test_invalid_schemas_are_rejected(bad, why):
    from src.schema import Schema

    with pytest.raises(ValidationError):
        Schema.model_validate(bad)


@pytest.mark.e6task1
def test_malformed_json_is_a_validation_error_not_a_crash():
    from src.schema import Schema

    with pytest.raises(ValidationError):
        Schema.model_validate_json('{"tables": [ {"name": "T", ')


@pytest.mark.e6task1
def test_llm_json_schema_is_constrained_and_self_contained():
    from src.schema import llm_json_schema

    js = llm_json_schema()
    json.dumps(js)  # serialisable: Ollama receives it as JSON
    assert set(js["$defs"]) == {"Table", "SchemaField", "Relationship"}
    assert js["additionalProperties"] is False  # extra="forbid" carried into the schema
    types = js["$defs"]["SchemaField"]["properties"]["type"]["enum"]
    assert {"uuid", "string", "timestamp", "enum"} <= set(types) and "varchar" not in types


@pytest.mark.e6task1
def test_llm_schema_requires_every_key_but_models_keep_defaults():
    """Optional keys were silently skipped by the constrained model (no PKs,
    nothing nullable); the LLM-facing schema requires all of them."""
    from src.schema import SchemaField, llm_json_schema

    js = llm_json_schema()
    for obj in [js, *js["$defs"].values()]:
        assert set(obj["required"]) == set(obj["properties"])
    assert SchemaField(name="x", type="string").nullable is False  # parsing stays lenient


# ---------------------------------------------------------------------------
# Epic 6, Task 2: extraction prompt (locate section, all chunks, constrained call)
# ---------------------------------------------------------------------------

DEMO_PDF = "./data/raw/demo_prd.pdf"


@pytest.fixture(scope="module")
def demo_index(tmp_path_factory):
    from src.indexing import build_index

    return build_index(DEMO_PDF, cache_dir=tmp_path_factory.mktemp("schema"))


def _hit(top, score, last=None):
    from src.chunking import make_chunk

    return {"chunk": make_chunk("x.pdf", 0, "t", [1], [top, last or top]), "score": score}


@pytest.mark.e6task2
def test_demo_data_section_is_found_by_retrieval(demo_index):
    from src.schema_extraction import find_data_section

    assert find_data_section(demo_index) == "5. Data Requirements"


@pytest.mark.e6task2
def test_section_vote_beats_a_single_stray_top_hit(monkeypatch):
    import src.schema_extraction as se

    hits = [_hit("2. Goals", 0.50), _hit("5. Data", 0.45), _hit("5. Data", 0.40), _hit("5. Data", 0.30)]
    monkeypatch.setattr(se, "retrieve", lambda store, q, k: hits)
    assert se.find_data_section(object()) == "5. Data"


@pytest.mark.e6task2
def test_no_headed_chunks_means_no_section(monkeypatch):
    import src.schema_extraction as se
    from src.chunking import make_chunk

    monkeypatch.setattr(se, "retrieve", lambda store, q, k: [{"chunk": make_chunk("x.pdf", 0, "t", [1], []), "score": 0.9}])
    with pytest.raises(ValueError, match="couldn't locate"):
        se.find_data_section(object())


@pytest.mark.e6task2
def test_section_chunks_returns_the_whole_section_in_order(demo_index):
    from src.schema_extraction import section_chunks

    chunks = section_chunks(demo_index, "5. Data Requirements")
    assert [c["heading_path"][-1] for c in chunks] == [
        "5. Data Requirements", "5.1 User", "5.2 NotificationPreference", "5.3 Template", "5.4 NotificationLog",
    ]
    assert chunks[-1]["pages"] == [4]  # the table that continues on page 4 isn't lost


@pytest.mark.e6task2
def test_section_chunks_unknown_section_raises(demo_index):
    from src.schema_extraction import section_chunks

    with pytest.raises(ValueError, match="no chunks under"):
        section_chunks(demo_index, "9. Nope")


@pytest.mark.e6task2
def test_all_chunks_in_document_order_on_both_stores(demo_index, tmp_path):
    from src.indexing import build_chroma_index

    chroma = build_chroma_index(DEMO_PDF, cache_dir=tmp_path)
    assert chroma.all_chunks() == demo_index.all_chunks()
    copy = demo_index.all_chunks()
    copy.clear()
    assert len(demo_index.all_chunks()) == 22  # returns a copy, not the store's list


@pytest.mark.e6task2
def test_schema_prompt_carries_every_demo_field_as_a_record(demo_index, gold):
    from src.schema_extraction import build_schema_messages, section_chunks

    system, user = build_schema_messages(section_chunks(demo_index, "5. Data Requirements"))
    assert system["role"] == "system" and user["role"] == "user"
    for t in gold.tables:
        for f in t.fields:
            assert f"Field: {f.name}; Type:" in user["content"], f"{t.name}.{f.name} missing from prompt"
    assert user["content"].count("[S") == 5


@pytest.mark.e6task2
@pytest.mark.parametrize("phrase", [
    "exactly as written", "Enum(a, b, c)", "primary_key: true", "references_table",
    "nullable: true ONLY if", "Do not invent", "assumptions",
])
def test_schema_system_prompt_states_each_rule(phrase):
    from src.schema_extraction import SCHEMA_SYSTEM_PROMPT

    assert phrase in SCHEMA_SYSTEM_PROMPT


@pytest.mark.e6task2
def test_schema_prompt_does_not_leak_demo_answers():
    """Rules must be general: no demo entity names beyond the one naming example."""
    from src.schema_extraction import SCHEMA_SYSTEM_PROMPT

    for name in ("NotificationPreference", "attempt_count", "opted_in", "Template.subject"):
        assert name not in SCHEMA_SYSTEM_PROMPT


@pytest.mark.e6task2
def test_generate_schema_json_sends_constrained_long_request(demo_index, monkeypatch):
    import src.schema_extraction as se
    from src.llm import LLMResponse
    from src.schema import llm_json_schema

    calls = []

    def fake_chat(messages, **kw):
        calls.append(kw)
        return LLMResponse('{"tables": []}', "m", 900, 800, 1.0, "stop")

    monkeypatch.setattr(se, "chat", fake_chat)
    draft = se.generate_schema_json(demo_index, model="m")
    (kw,) = calls
    assert kw["format"] == llm_json_schema()
    assert kw["max_tokens"] == se.SCHEMA_MAX_TOKENS >= 4096
    assert kw["timeout"] == se.SCHEMA_TIMEOUT_S
    assert draft.section == "5. Data Requirements" and len(draft.sources) == 5
    assert draft.raw_json == '{"tables": []}'


@pytest.mark.e6task2
def test_section_override_skips_auto_detection(demo_index, monkeypatch):
    import src.schema_extraction as se
    from src.llm import LLMResponse

    monkeypatch.setattr(se, "find_data_section", lambda *a, **kw: pytest.fail("should not auto-detect"))
    monkeypatch.setattr(se, "chat", lambda m, **kw: LLMResponse("{}", "m", 1, 1, 0.1, "stop"))
    assert se.generate_schema_json(demo_index, section="4. Functional Requirements").section == "4. Functional Requirements"


@pytest.mark.e6task2
def test_chat_passes_format_and_timeout_to_ollama(monkeypatch):
    import ollama

    import src.llm as llm

    seen = {}

    class Client:
        def chat(self, **kw):
            seen.update(kw)
            return ollama.ChatResponse(model="m", message=ollama.Message(role="assistant", content="{}"),
                                       done=True, done_reason="stop", prompt_eval_count=1, eval_count=1)

    def fake_get_client(host, timeout):
        seen["timeout"] = timeout
        return Client()

    monkeypatch.setattr(llm, "get_client", fake_get_client)
    llm.chat([{"role": "user", "content": "x"}], format={"type": "object"}, timeout=600)
    assert seen["format"] == {"type": "object"} and seen["timeout"] == 600


@pytest.mark.e6task2
@pytest.mark.ollama
def test_real_schema_draft_validates_with_keys_and_relationships(demo_index):
    """~70 s with qwen2.5:7b. Full comparison against the gold schema: Task 4."""
    from tests.test_llm import _ollama_available

    if not _ollama_available():
        pytest.skip("Ollama server with qwen2.5:7b not available")
    from src.schema import Schema
    from src.schema_extraction import generate_schema_json

    draft = generate_schema_json(demo_index)
    assert draft.llm.done_reason == "stop"  # not cut off at max_tokens
    s = Schema.model_validate_json(draft.raw_json)
    assert [t.name for t in s.tables] == ["User", "NotificationPreference", "Template", "NotificationLog"]
    assert all([f.name for f in t.fields if f.primary_key] == ["id"] for t in s.tables)
    assert sum(len(t.relationships) for t in s.tables) == 3
