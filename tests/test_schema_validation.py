"""Tests for parsing/validating LLM schema output and the repair loop (Epic 6, Task 3).

Run with:  uv run pytest tests/test_schema_validation.py -v
"""

import copy
import json
from pathlib import Path

import pytest

GOLD = json.loads((Path(__file__).parent / "fixtures" / "demo_schema.json").read_text(encoding="utf-8"))
DEMO_PDF = "./data/raw/demo_prd.pdf"


def gold():
    return copy.deepcopy(GOLD)


def tables(data):
    return {t["name"]: t for t in data["tables"]}


def field(data, table, name):
    return next(f for f in tables(data)[table]["fields"] if f["name"] == name)


def parse(data):
    from src.schema_validation import parse_schema

    return parse_schema(json.dumps(data))


# ---------------------------------------------------------------------------
# Layer 1: JSON syntax
# ---------------------------------------------------------------------------


@pytest.mark.e6task3
def test_gold_schema_is_ok_with_no_errors_or_warnings():
    r = parse(gold())
    assert r.ok and r.errors == [] and r.warnings == []


@pytest.mark.e6task3
@pytest.mark.parametrize("wrap", ["```json\n{}\n```", "```\n{}\n```", "  ```json\n{}\n```  "])
def test_code_fences_are_stripped(wrap):
    from src.schema_validation import parse_schema

    assert parse_schema(wrap.replace("{}", json.dumps(GOLD))).ok


@pytest.mark.e6task3
@pytest.mark.parametrize("raw", ["", "   \n"])
def test_empty_output_is_reported(raw):
    from src.schema_validation import parse_schema

    r = parse_schema(raw)
    assert not r.ok and r.schema is None and r.errors == ["empty output: no JSON at all"]


@pytest.mark.e6task3
def test_truncated_json_is_reported_as_cut_off():
    from src.schema_validation import parse_schema

    r = parse_schema(json.dumps(GOLD)[:500])
    assert r.schema is None
    assert r.errors[0].startswith("malformed JSON at line 1")
    assert "cut off" in r.errors[0]


@pytest.mark.e6task3
def test_malformed_json_in_the_middle_is_not_called_truncated():
    from src.schema_validation import parse_schema

    r = parse_schema('{"tables": [ {"name": "T",, "fields": []} ]}')
    assert r.errors[0].startswith("malformed JSON") and "cut off" not in r.errors[0]


@pytest.mark.e6task3
def test_prose_instead_of_json_is_malformed_not_a_crash():
    from src.schema_validation import parse_schema

    assert parse_schema("Here is your schema: tables User and Template.").errors[0].startswith("malformed JSON")


# ---------------------------------------------------------------------------
# Layer 2: structure, reported with table/field names
# ---------------------------------------------------------------------------


@pytest.mark.e6task3
def test_structure_errors_name_the_table_and_field():
    data = gold()
    field(data, "Template", "subject")["type"] = "varchar"
    field(data, "User", "email")["colour"] = "red"
    del field(data, "NotificationLog", "status")["enum_values"]
    errors = parse(data).errors
    assert any(e.startswith("Template.subject.type: Input should be") for e in errors)
    assert "User.email.colour: unknown key (not part of the schema)" in errors
    assert "NotificationLog.status: enum field 'status' needs enum_values" in errors


@pytest.mark.e6task3
def test_all_structure_errors_are_reported_at_once():
    data = gold()
    field(data, "User", "id")["type"] = "guid"
    field(data, "Template", "body")["type"] = "blob"
    assert len(parse(data).errors) == 2


@pytest.mark.e6task3
def test_missing_required_key_is_described_plainly():
    data = gold()
    del tables(data)["User"]["source_section"]
    assert "User.source_section: required key is missing" in parse(data).errors


@pytest.mark.e6task3
def test_nameless_item_falls_back_to_its_index():
    data = gold()
    del tables(data)["User"]["fields"][2]["name"]
    assert "User.fields[2].name: required key is missing" in parse(data).errors


# ---------------------------------------------------------------------------
# Layer 3: meaning (checks across tables)
# ---------------------------------------------------------------------------


@pytest.mark.e6task3
@pytest.mark.parametrize("mutate,error", [
    (lambda d: field(d, "User", "id").update(primary_key=False), "User has no primary key"),
    (lambda d: field(d, "User", "id").update(nullable=True), "User.id is a primary key but marked nullable"),
    (lambda d: d["tables"].append(copy.deepcopy(tables(d)["User"])), "table User is defined 2 times"),
    (lambda d: tables(d)["User"]["fields"].append(dict(field(d, "User", "email"))), "User.email is defined 2 times"),
    (lambda d: field(d, "Template", "channel").update(enum_values=["email", "sms", "email"]),
     "Template.channel lists enum value(s) more than once: email"),
    (lambda d: tables(d)["NotificationLog"]["relationships"][1].update(references_table="Templates"),
     "relationship NotificationLog.template_id -> Templates.id: there is no table Templates"),
    (lambda d: tables(d)["NotificationLog"]["relationships"][0].update(field="owner_id"),
     "relationship NotificationLog.owner_id -> User.id: NotificationLog has no field owner_id"),
    (lambda d: tables(d)["NotificationLog"]["relationships"][0].update(references_field="uuid"),
     "relationship NotificationLog.user_id -> User.uuid: User has no field uuid"),
    (lambda d: field(d, "NotificationPreference", "user_id").update(type="integer"),
     "relationship NotificationPreference.user_id -> User.id: type integer doesn't match uuid"),
])
def test_meaning_errors(mutate, error):
    data = gold()
    mutate(data)
    r = parse(data)
    assert error in r.errors, r.errors
    assert not r.ok
    assert r.schema is not None  # structurally fine: the schema is kept for display/repair


def _point_fk_at_non_key(data):
    """Make NotificationLog.user_id reference User.email (same type, not a key)."""
    tables(data)["NotificationLog"]["relationships"][0]["references_field"] = "email"
    field(data, "User", "email")["type"] = "uuid"


@pytest.mark.e6task3
@pytest.mark.parametrize("mutate,warning", [
    (lambda d: field(d, "NotificationPreference", "user_id").update(primary_key=True),
     "NotificationPreference has a composite primary key (id, user_id)"),
    (lambda d: tables(d)["NotificationLog"]["relationships"].pop(1),
     "NotificationLog.template_id looks like a foreign key but has no relationship"),
    (lambda d: _point_fk_at_non_key(d),
     "relationship NotificationLog.user_id -> User.email: target is not a primary key"),
    (lambda d: tables(d)["NotificationLog"]["relationships"].append(
        {"field": "user_id", "references_table": "User", "references_field": "id"}),
     "NotificationLog.user_id has more than one relationship"),
])
def test_warnings_do_not_block(mutate, warning):
    data = gold()
    mutate(data)
    r = parse(data)
    assert warning in r.warnings, r.warnings
    assert r.ok, r.errors


@pytest.mark.e6task3
def test_broken_relationship_does_not_also_trigger_the_fk_heuristic():
    """Regression: a relationship with a bad target still counts as a link."""
    data = gold()
    tables(data)["NotificationLog"]["relationships"][1]["references_table"] = "Templates"
    assert not any("looks like a foreign key" in w for w in parse(data).warnings)


# ---------------------------------------------------------------------------
# Repair loop (scripted LLM)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def demo_index(tmp_path_factory):
    from src.indexing import build_index

    return build_index(DEMO_PDF, cache_dir=tmp_path_factory.mktemp("repair"))


def _broken():
    data = gold()
    field(data, "User", "id")["primary_key"] = False
    return json.dumps(data)


@pytest.fixture
def scripted(monkeypatch):
    """chat() returns the given replies in order and records every call."""
    import src.schema_extraction as se
    from src.llm import LLMResponse

    calls = []

    def install(*replies, done_reason="stop"):
        queue = list(replies)

        def fake_chat(messages, **kw):
            calls.append(messages)
            return LLMResponse(queue.pop(0), "m", 1000, 1000, 1.0, done_reason)

        monkeypatch.setattr(se, "chat", fake_chat)
        return calls

    return install


@pytest.mark.e6task3
def test_valid_first_attempt_makes_no_repair_call(demo_index, scripted):
    from src.schema_extraction import extract_schema

    calls = scripted(json.dumps(GOLD))
    x = extract_schema(demo_index)
    assert x.ok and not x.repaired and len(x.attempts) == 1 and len(calls) == 1


@pytest.mark.e6task3
def test_invalid_first_attempt_is_repaired(demo_index, scripted):
    from src.schema_extraction import extract_schema

    calls = scripted(_broken(), json.dumps(GOLD))
    x = extract_schema(demo_index)
    assert x.ok and x.repaired and len(x.attempts) == 2
    assert x.attempts[0].report.errors == ["User has no primary key"]

    # the repair conversation: original messages + model's own JSON + the error list
    first, repair = calls
    assert repair[:2] == first
    assert repair[2] == {"role": "assistant", "content": _broken()}
    assert repair[3]["role"] == "user" and "- User has no primary key" in repair[3]["content"]


@pytest.mark.e6task3
def test_repair_is_capped_and_result_reports_errors(demo_index, scripted):
    from src.schema_extraction import extract_schema

    calls = scripted(_broken(), _broken())
    x = extract_schema(demo_index)
    assert not x.ok and len(x.attempts) == 2 and len(calls) == 2
    assert x.report.errors == ["User has no primary key"]
    assert x.schema is not None  # still available to show


@pytest.mark.e6task3
def test_max_repairs_zero_disables_repair(demo_index, scripted):
    from src.schema_extraction import extract_schema

    calls = scripted(_broken())
    assert not extract_schema(demo_index, max_repairs=0).ok and len(calls) == 1


@pytest.mark.e6task3
def test_cut_off_output_is_not_repaired(demo_index, scripted, caplog):
    from src.schema_extraction import extract_schema

    calls = scripted(json.dumps(GOLD)[:500], done_reason="length")
    x = extract_schema(demo_index)
    assert not x.ok and len(calls) == 1
    assert any("cut off" in r.getMessage() for r in caplog.records)


@pytest.mark.e6task3
def test_malformed_json_gets_a_repair_too(demo_index, scripted):
    from src.schema_extraction import extract_schema

    calls = scripted('{"tables": [ {"name": "T",, }', json.dumps(GOLD))
    x = extract_schema(demo_index)
    assert x.ok and x.repaired
    assert "malformed JSON" in calls[1][3]["content"]


# ---------------------------------------------------------------------------
# Real model
# ---------------------------------------------------------------------------


@pytest.mark.e6task3
@pytest.mark.ollama
def test_real_model_repairs_an_injected_error(demo_index):
    """~85 s. Hands qwen2.5:7b a broken schema + the error list; it must fix
    exactly the errors and leave the rest matching the expected schema."""
    from tests.test_llm import _ollama_available

    if not _ollama_available():
        pytest.skip("Ollama server with qwen2.5:7b not available")
    from src.schema import Schema
    from src.schema_extraction import _schema_chat, build_schema_messages, repair_messages, section_chunks
    from src.schema_validation import parse_schema

    data = gold()
    field(data, "User", "id")["primary_key"] = False
    tables(data)["NotificationLog"]["relationships"][1]["references_table"] = "Templates"
    raw = json.dumps(data, indent=2)
    before = parse_schema(raw)
    assert len(before.errors) == 2

    messages = build_schema_messages(section_chunks(demo_index, "5. Data Requirements"))
    after = parse_schema(_schema_chat(repair_messages(messages, raw, before.errors), "qwen2.5:7b").text)
    assert after.ok, after.errors

    def shape(s):
        return [{**t.model_dump(exclude={"fields"}), "fields": [f.model_dump(exclude={"description"}) for f in t.fields]}
                for t in s.tables]

    assert shape(after.schema) == shape(Schema.model_validate(GOLD))
