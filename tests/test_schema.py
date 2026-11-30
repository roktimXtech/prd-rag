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
