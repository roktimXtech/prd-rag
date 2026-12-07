"""Tests for the Streamlit UI (Epic 7, Task 2).

Helpers in src/ui.py are tested directly. app.py is run headless with
Streamlit's AppTest; the PDF list, model warm-up, answer() and
extract_schema() are replaced, so no browser, model or data/raw contents
are involved.
Run with:  uv run pytest tests/test_ui.py -v
"""

import json
from pathlib import Path

import pytest

DEMO_PDF = Path("data/raw/demo_prd.pdf")
APP = str(Path(__file__).resolve().parent.parent / "app.py")  # AppTest resolves relative to this file
GOLD = (Path(__file__).parent / "fixtures" / "demo_schema.json").read_text(encoding="utf-8")


def _answer(question, text="Encrypted at rest [S1].", cited=True, extra_source=False):
    from src.chunking import make_chunk
    from src.llm import LLMResponse
    from src.rag import Answer, Citation

    chunk = make_chunk("demo_prd.pdf", 0, "All PII must be encrypted at rest.", [5], ["6. Non-Functional Requirements"])
    sources = [chunk]
    if extra_source:
        sources.append(make_chunk("demo_prd.pdf", 1, "x", [1], ["2. Goals"]))
    citations = [Citation(1, chunk)] if cited else []
    return Answer(question, text, sources, citations, [], [], LLMResponse(text, "m", 1, 1, 0.4, "stop"))


# ---------------------------------------------------------------------------
# Helpers (src/ui.py)
# ---------------------------------------------------------------------------


@pytest.mark.e7task2
@pytest.mark.parametrize("name,expected", [
    ("Rental App v2.pdf", "Rental_App_v2.pdf"),
    ("../../etc/passwd.pdf", "passwd.pdf"),        # no directory traversal
    ("C:\\docs\\spec.PDF", "C_docs_spec.pdf"),     # Windows-style name, upper-case ext
    ("....pdf", "upload.pdf"),
])
def test_safe_pdf_name(name, expected):
    from src.ui import safe_pdf_name

    assert safe_pdf_name(name) == expected


@pytest.mark.e7task2
@pytest.mark.parametrize("name", ["notes.txt", "spec.pdf.exe", "noextension"])
def test_non_pdf_names_are_rejected(name):
    from src.ui import safe_pdf_name

    with pytest.raises(ValueError, match="not a .pdf"):
        safe_pdf_name(name)


@pytest.mark.e7task2
def test_save_upload_writes_pdf_and_checks_content(tmp_path, monkeypatch):
    import src.ui as ui

    path = ui.save_upload("My PRD.pdf", b"%PDF-1.7 ...", tmp_path)
    assert path == tmp_path / "My_PRD.pdf" and path.read_bytes() == b"%PDF-1.7 ..."
    with pytest.raises(ValueError, match="doesn't look like a PDF"):
        ui.save_upload("fake.pdf", b"<html>", tmp_path)
    monkeypatch.setattr(ui, "MAX_UPLOAD_MB", 0)
    with pytest.raises(ValueError, match="larger than"):
        ui.save_upload("big.pdf", b"%PDF-1.7 ...", tmp_path)


@pytest.mark.e7task2
def test_list_pdfs_only_pdfs_sorted(tmp_path):
    from src.ui import list_pdfs

    for name in ("b.pdf", "a.pdf", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "dir.pdf").mkdir()
    assert [p.name for p in list_pdfs(tmp_path)] == ["a.pdf", "b.pdf"]


@pytest.mark.e7task2
@pytest.mark.parametrize("text,cited,expected", [
    ("Encrypted at rest [S1].", True, None),
    ("The PRD does not specify this.", False, ("info", "No answer in the PRD - nothing to cite.")),
    ("Encrypted at rest.", False, ("warning", "This answer cites no valid source, so it may not come from the PRD.")),
    ("The PRD does not specify this. [S1] mentions PII but not retention.", True,
     ("info", "The PRD doesn't answer this directly - the cited sources show what it does say.")),
])
def test_answer_status(text, cited, expected):
    from src.ui import answer_status

    assert answer_status(_answer("q", text, cited)) == expected


@pytest.mark.e7task2
def test_cited_and_uncited_sources():
    from src.ui import cited_sources, uncited_sources

    a = _answer("q", extra_source=True)
    assert cited_sources(a) == [("[S1] 6. Non-Functional Requirements (p5)", "All PII must be encrypted at rest.")]
    assert uncited_sources(a) == ["[S2] 2. Goals (p1)"]


@pytest.mark.e7task2
def test_table_rows_show_keys_enums_and_nullability():
    from src.schema import Schema
    from src.ui import schema_summary, table_rows

    s = Schema.model_validate_json(GOLD)
    log = table_rows(s.table("NotificationLog"))
    assert log[0] == {"field": "id", "type": "uuid", "key": "PK", "nullable": "", "description": "Unique identifier"}
    assert log[1]["key"] == "FK -> User.id"
    assert log[4]["type"] == "enum (queued, sent, delivered, failed, skipped)"
    assert table_rows(s.table("Template"))[3]["nullable"] == "yes"
    assert schema_summary(s) == "4 tables, 22 fields, 3 relationships"


# ---------------------------------------------------------------------------
# app.py, headless (AppTest)
# ---------------------------------------------------------------------------


@pytest.fixture
def app(monkeypatch):
    """Start the app with fakes; returns (AppTest, record of answer() calls)."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    import src.chat_loop
    import src.llm
    import src.rag
    import src.ui

    st.cache_resource.clear()  # warm-up/index caches persist across AppTests in one process
    calls = []
    state = {"answer": _answer, "warm": lambda model: None}

    monkeypatch.setattr(src.ui, "list_pdfs", lambda directory=None: [DEMO_PDF])
    monkeypatch.setattr(src.llm, "installed_ollama_models", lambda host=None: ["qwen2.5:7b", "llama3.2:3b"])
    monkeypatch.setattr(src.chat_loop, "warm_up", lambda model: state["warm"](model))

    def fake_answer(store, question, k, model):
        calls.append({"question": question, "k": k, "model": model})
        result = state["answer"](question)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(src.rag, "answer", fake_answer)

    def start(**overrides):
        state.update(overrides)
        return AppTest.from_file(APP, default_timeout=120).run()

    return start, calls


def _ask(at, question):
    at.chat_input[0].set_value(question).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.mark.e7task2
def test_app_starts_with_the_index_loaded(app):
    start, _ = app
    at = start()
    assert not at.exception
    assert at.caption[0].value.startswith("demo_prd.pdf: 22 chunks indexed - model ")
    assert [t.label for t in at.tabs] == ["💬 Ask", "🗂️ Schema"]


@pytest.mark.e7task2
def test_question_shows_answer_and_expandable_sources(app):
    start, calls = app
    at = _ask(start(), "Is personal data protected?")
    md = [m.value for m in at.markdown]
    assert "Is personal data protected?" in md and "Encrypted at rest [S1]." in md
    assert [e.label for e in at.expander] == ["Sources (1)"]
    assert "**[S1] 6. Non-Functional Requirements (p5)**" in md
    assert calls[0]["k"] == 4


@pytest.mark.e7task2
def test_settings_from_sidebar_reach_answer(app):
    start, calls = app
    at = start()
    at.sidebar.slider[0].set_value(7)
    model_box = next(b for b in at.sidebar.selectbox if b.label == "Model")
    assert model_box.options[:2] == ["qwen2.5:7b (Ollama, local)", "llama3.2:3b (Ollama, local)"]
    assert "gemini-3.1-flash-lite (Gemini, cloud)" in model_box.options
    model_box.select("llama3.2:3b")
    at.run()
    _ask(at, "q?")
    assert calls[-1] == {"question": "q?", "k": 7, "model": "llama3.2:3b"}


@pytest.mark.e7task2
def test_model_dropdown_other_accepts_a_typed_name(app):
    start, calls = app
    at = start()
    next(b for b in at.sidebar.selectbox if b.label == "Model").select("Other...")
    at.run()
    at.sidebar.text_input[0].set_value("gemini-3.5-flash-lite")
    at.run()
    _ask(at, "q?")
    assert calls[-1]["model"] == "gemini-3.5-flash-lite"


@pytest.mark.e7task2
def test_conversation_history_survives_reruns(app):
    start, _ = app
    at = _ask(_ask(start(), "first?"), "second?")
    md = [m.value for m in at.markdown]
    assert md.index("first?") < md.index("second?")
    assert len(at.chat_message) == 4  # 2 user + 2 assistant


@pytest.mark.e7task2
def test_clear_conversation(app):
    start, _ = app
    at = _ask(start(), "first?")
    at.sidebar.button[0].click().run()
    assert len(at.chat_message) == 0


@pytest.mark.e7task2
def test_not_found_and_uncited_answers_are_flagged(app):
    start, _ = app
    at = _ask(start(answer=lambda q: _answer(q, "The PRD does not specify this.", cited=False)), "pricing?")
    assert [i.value for i in at.info] == ["No answer in the PRD - nothing to cite."]
    assert not at.expander

    at = _ask(start(answer=lambda q: _answer(q, "It uses AWS.", cited=False)), "cloud?")
    assert "may not come from the PRD" in at.warning[0].value


@pytest.mark.e7task2
def test_llm_error_on_a_question_is_shown_and_not_kept_in_history(app):
    from src.llm import LLMError

    start, _ = app
    at = _ask(start(answer=lambda q: LLMError("Can't reach Ollama.")), "q?")
    assert at.error[0].value == "Can't reach Ollama."
    at.run()  # rerun: the failed exchange isn't replayed as history
    assert len(at.chat_message) == 0


@pytest.mark.e7task2
def test_ollama_down_at_start_stops_with_a_message(app):
    from src.llm import LLMError

    def down(model):
        raise LLMError("Can't reach Ollama. Start it with `ollama serve`.")

    start, _ = app
    at = start(warm=down)
    assert "Start it with `ollama serve`" in at.error[0].value
    assert not at.tabs and not at.chat_input


@pytest.mark.e7task2
def test_no_pdfs_shows_upload_hint(monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    import src.ui

    st.cache_resource.clear()
    monkeypatch.setattr(src.ui, "list_pdfs", lambda directory=None: [])
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert "No PDFs in data/raw" in at.sidebar.warning[0].value


@pytest.mark.e7task2
@pytest.mark.parametrize("raw,expect_ok", [(GOLD, True), (None, False)])
def test_schema_tab_shows_tables_or_errors(app, monkeypatch, raw, expect_ok):
    import src.schema_extraction as se
    from src.llm import LLMResponse
    from src.schema_validation import parse_schema

    if raw is None:  # a schema whose User table has no primary key
        data = json.loads(GOLD)
        data["tables"][0]["fields"][0]["primary_key"] = False
        raw = json.dumps(data)
    result = se.SchemaExtraction("5. Data Requirements", [], [
        se.Attempt(raw, parse_schema(raw), LLMResponse(raw, "m", 1, 1, 60.0, "stop")),
    ])
    monkeypatch.setattr(se, "extract_schema", lambda store, model: result)

    start, _ = app
    at = start()
    next(b for b in at.button if b.label == "Extract schema").click().run()
    assert not at.exception, [e.value for e in at.exception]
    if expect_ok:
        assert at.success[0].value == "Valid schema from '5. Data Requirements': 4 tables, 22 fields, 3 relationships"
        assert len(at.dataframe) == 4
        assert [s.value for s in at.subheader] == ["User", "NotificationPreference", "Template", "NotificationLog"]
    else:
        errors = [e.value for e in at.error]
        assert "Schema still invalid after 1 attempt(s)" in errors and "User has no primary key" in errors
