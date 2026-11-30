"""Tests for scoring a generated schema against the expected one (Epic 6, Task 4).

Run with:  uv run pytest tests/test_schema_compare.py -v
"""

import copy
import json
from pathlib import Path

import pytest

GOLD_PATH = Path(__file__).parent / "fixtures" / "demo_schema.json"
GOLD = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
DEMO_PDF = "./data/raw/demo_prd.pdf"


def schema(data):
    from src.schema import Schema

    return Schema.model_validate(data)


def tables(data):
    return {t["name"]: t for t in data["tables"]}


def field(data, table, name):
    return next(f for f in tables(data)[table]["fields"] if f["name"] == name)


def compare(data):
    from src.schema_compare import compare_schemas

    return compare_schemas(schema(GOLD), schema(data))


# ---------------------------------------------------------------------------
# Epic 6, Task 4: scoring
# ---------------------------------------------------------------------------


@pytest.mark.e6task4
def test_identical_schemas_score_perfectly():
    from src.schema_compare import ATTRIBUTES

    c = compare(copy.deepcopy(GOLD))
    assert c.exact and c.differences == []
    assert (c.table_recall, c.table_precision, c.field_recall, c.field_precision) == (1, 1, 1, 1)
    assert all(c.attribute_accuracy(a) == 1 for a in ATTRIBUTES)
    assert (c.relationship_recall, c.relationship_precision) == (1, 1)
    assert (c.expected_fields, c.found_fields, c.attribute_checks["enum_values"]) == (22, 22, 4)


@pytest.mark.e6task4
def test_descriptions_assumptions_and_sections_are_not_scored():
    data = copy.deepcopy(GOLD)
    field(data, "User", "email")["description"] = "something else"
    data["assumptions"] = []
    assert compare(data).exact


@pytest.mark.e6task4
def test_missing_table_lowers_table_and_field_recall():
    data = copy.deepcopy(GOLD)
    data["tables"] = [t for t in data["tables"] if t["name"] != "NotificationPreference"]  # its FK goes with it
    c = compare(data)
    assert c.table_recall == 0.75 and c.table_precision == 1.0
    assert (c.found_fields, c.expected_fields) == (18, 22)
    assert "missing table NotificationPreference (4 fields)" in c.differences
    assert "missing relationship NotificationPreference.user_id -> User.id" in c.differences


@pytest.mark.e6task4
def test_invented_table_and_field_lower_precision_only():
    data = copy.deepcopy(GOLD)
    data["tables"].append({"name": "AuditLog", "source_section": "?",
                           "fields": [{"name": "id", "type": "uuid", "primary_key": True}]})
    tables(data)["User"]["fields"].append({"name": "age", "type": "integer"})
    c = compare(data)
    assert c.table_recall == 1.0 and c.table_precision == 0.8
    # Generated fields: 22 real + User.age + AuditLog.id, both invented -> 22/24.
    assert c.field_recall == 1.0 and c.field_precision == 22 / 24
    assert "extra table AuditLog (not in the expected schema)" in c.differences
    assert "extra field User.age (not in the expected schema)" in c.differences


@pytest.mark.e6task4
def test_wrong_attributes_are_counted_and_described():
    data = copy.deepcopy(GOLD)
    field(data, "Template", "body")["type"] = "string"
    field(data, "Template", "subject")["nullable"] = False
    field(data, "NotificationLog", "status")["enum_values"] = ["queued", "sent", "failed"]
    field(data, "User", "email")["primary_key"] = True
    c = compare(data)
    assert c.attribute_correct["type"] == 21 and c.attribute_accuracy("type") == 21 / 22
    assert c.attribute_accuracy("nullable") == 21 / 22
    assert c.attribute_accuracy("enum_values") == 3 / 4
    assert c.attribute_accuracy("primary_key") == 21 / 22
    assert set(c.differences) == {
        "Template.body: type expected 'text', got 'string'",
        "Template.subject: nullable expected True, got False",
        "NotificationLog.status: enum_values expected ['queued', 'sent', 'delivered', 'failed', 'skipped'], "
        "got ['queued', 'sent', 'failed']",
        "User.email: primary_key expected False, got True",
    }


@pytest.mark.e6task4
def test_enum_order_matters():
    """The prompt asks for values 'in the same order' as the PRD."""
    data = copy.deepcopy(GOLD)
    field(data, "Template", "channel")["enum_values"] = ["sms", "email", "push"]
    assert compare(data).attribute_accuracy("enum_values") == 3 / 4


@pytest.mark.e6task4
def test_enum_values_only_checked_where_an_enum_is_involved():
    data = copy.deepcopy(GOLD)
    f = field(data, "User", "name")
    f["type"], f["enum_values"] = "enum", ["a"]  # wrongly became an enum
    c = compare(data)
    assert c.attribute_checks["enum_values"] == 5  # the 4 real enums + this one
    assert "User.name: type expected 'string', got 'enum'" in c.differences


@pytest.mark.e6task4
def test_relationship_recall_and_precision():
    data = copy.deepcopy(GOLD)
    rels = tables(data)["NotificationLog"]["relationships"]
    rels[1]["references_table"] = "User"  # template_id -> User.id: one missed, one invented
    c = compare(data)
    assert c.relationship_recall == 2 / 3 and c.relationship_precision == 2 / 3
    assert "missing relationship NotificationLog.template_id -> Template.id" in c.differences
    assert "extra relationship NotificationLog.template_id -> User.id" in c.differences


@pytest.mark.e6task4
def test_names_must_match_exactly():
    data = copy.deepcopy(GOLD)
    field(data, "User", "phone_number")["name"] = "phoneNumber"
    c = compare(data)
    assert "missing field User.phone_number" in c.differences
    assert "extra field User.phoneNumber (not in the expected schema)" in c.differences


@pytest.mark.e6task4
def test_report_shows_metrics_and_differences():
    from src.schema_compare import comparison_report

    data = copy.deepcopy(GOLD)
    field(data, "Template", "body")["type"] = "string"
    from src.schema_compare import compare_schemas
    text = comparison_report(compare_schemas(schema(GOLD), schema(data)))
    assert "type           accuracy  95.5%  (21/22)" in text
    assert "  - Template.body: type expected 'text', got 'string'" in text
    assert "exact match" in comparison_report(compare(copy.deepcopy(GOLD)))


# ---------------------------------------------------------------------------
# CLI --schema (scripted extraction)
# ---------------------------------------------------------------------------


@pytest.fixture
def run_schema_cli(tmp_path, monkeypatch, capsys):
    import main
    from src.indexing import build_index

    monkeypatch.setitem(main.STORES, "numpy", lambda pdf, **kw: build_index(pdf, cache_dir=tmp_path, **kw))

    def run(reply_json, *argv, bad_first=None):
        import src.schema_extraction as se
        from src.llm import LLMResponse

        replies = [r for r in (bad_first, reply_json) if r is not None]
        monkeypatch.setattr(se, "chat", lambda m, **kw: LLMResponse(replies.pop(0), "m", 1, 1, 0.1, "stop"))
        monkeypatch.setattr("sys.argv", ["main.py", DEMO_PDF, "--schema", "--out", str(tmp_path / "s.json"), *argv])
        try:
            main.main()
            code = 0
        except SystemExit as e:
            code = e.code
        out = capsys.readouterr()
        return code, out.out, out.err, tmp_path / "s.json"

    return run


@pytest.mark.e6task4
def test_cli_schema_prints_saves_and_scores(run_schema_cli):
    code, out, _, saved = run_schema_cli(json.dumps(GOLD), "--expected", str(GOLD_PATH))
    assert code == 0
    assert "Schema from '5. Data Requirements' (5 chunks): valid" in out
    assert "  subject          string                                       NULL" in out
    assert "  FK template_id -> Template.id" in out
    assert "exact match" in out
    assert json.loads(saved.read_text()) == schema(GOLD).model_dump(mode="json")


@pytest.mark.e6task4
def test_cli_schema_reports_repair(run_schema_cli):
    broken = copy.deepcopy(GOLD)
    field(broken, "User", "id")["primary_key"] = False
    code, out, _, _ = run_schema_cli(json.dumps(GOLD), bad_first=json.dumps(broken))
    assert code == 0 and "valid after 1 repair(s)" in out


@pytest.mark.e6task4
def test_cli_invalid_schema_exits_1_but_still_saves_for_inspection(run_schema_cli):
    broken = copy.deepcopy(GOLD)
    field(broken, "User", "id")["primary_key"] = False
    code, out, _, saved = run_schema_cli(json.dumps(broken), "--max-repairs", "0")
    assert code == 1
    assert "INVALID after 1 attempt(s)" in out and "  - User has no primary key" in out
    assert saved.exists()


@pytest.mark.e6task4
def test_cli_bad_expected_file_fails_before_generation(run_schema_cli, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    code, _, err, _ = run_schema_cli("unused", "--expected", str(bad))
    assert code == 2 and "--expected" in err


@pytest.mark.e6task4
def test_cli_unknown_section_is_a_usage_error(run_schema_cli):
    code, _, err, _ = run_schema_cli("unused", "--section", "9. Nope")
    assert code == 2 and "no chunks under section '9. Nope'" in err


# ---------------------------------------------------------------------------
# Real model, end to end
# ---------------------------------------------------------------------------


@pytest.mark.e6task4
@pytest.mark.ollama
def test_real_demo_schema_scores_perfectly(tmp_path):
    """~70 s: retrieval-located section -> qwen2.5:7b -> validate -> score."""
    from tests.test_llm import _ollama_available

    if not _ollama_available():
        pytest.skip("Ollama server with qwen2.5:7b not available")
    from src.indexing import build_index
    from src.schema_compare import compare_schemas, comparison_report
    from src.schema_extraction import extract_schema

    x = extract_schema(build_index(DEMO_PDF, cache_dir=tmp_path))
    assert x.ok, x.report.errors
    c = compare_schemas(schema(GOLD), x.schema)
    assert c.exact, comparison_report(c)
