"""Tests for the end-to-end RAG pipeline (Epic 5, Task 3).

Unit tests replace the LLM with a scripted fake. Tests marked `ollama` run
the real model and are skipped when the server isn't available.
Run with:  uv run pytest tests/test_rag.py -v
"""

import pytest

from tests.test_llm import needs_ollama

DEMO_PDF = "./data/raw/demo_prd.pdf"


def _chunk(i, path=("S",), pages=(1,)):
    from src.chunking import make_chunk

    return make_chunk("x.pdf", i, f"text {i}", list(pages), list(path))


@pytest.fixture(scope="module")
def demo_index(tmp_path_factory):
    from src.indexing import build_index

    return build_index(DEMO_PDF, cache_dir=tmp_path_factory.mktemp("rag"))


@pytest.fixture
def scripted_llm(monkeypatch):
    """Replace chat() with a fake that returns a fixed reply and records prompts."""
    import src.rag as rag
    from src.llm import LLMResponse

    calls = []

    def install(reply):
        def fake_chat(messages, model="m"):
            calls.append({"messages": messages, "model": model})
            return LLMResponse(reply, model, 100, 10, 0.1, "stop")

        monkeypatch.setattr(rag, "chat", fake_chat)
        return calls

    return install


# ---------------------------------------------------------------------------
# Citations
# ---------------------------------------------------------------------------


@pytest.mark.e5task3
def test_citations_map_to_sources_in_order_of_first_mention():
    from src.rag import parse_citations

    sources = [_chunk(i) for i in range(4)]
    cits, invalid = parse_citations("A [S3]. B [S1][S3]. C [S1].", sources)
    assert [(c.number, c.chunk) for c in cits] == [(3, sources[2]), (1, sources[0])]
    assert invalid == []


@pytest.mark.e5task3
def test_out_of_range_citations_are_reported_not_hidden():
    from src.rag import parse_citations

    cits, invalid = parse_citations("X [S2] [S7] [S0] [S7]", [_chunk(0), _chunk(1)])
    assert [c.number for c in cits] == [2]
    assert invalid == [7, 0]


@pytest.mark.e5task3
def test_no_citations():
    from src.rag import parse_citations

    assert parse_citations("Plain answer.", [_chunk(0)]) == ([], [])


# ---------------------------------------------------------------------------
# answer() with a scripted LLM
# ---------------------------------------------------------------------------


@pytest.mark.e5task3
def test_answer_chains_retrieval_prompt_and_llm(demo_index, scripted_llm):
    from src.rag import answer

    calls = scripted_llm("Up to 3 times with exponential backoff [S1].")
    a = answer(demo_index, "How many times is a failed notification retried?", k=3, model="mymodel")

    (call,) = calls
    assert call["model"] == "mymodel"
    user = call["messages"][1]["content"]
    assert "Question: How many times is a failed notification retried?" in user
    assert user.count("[S") >= 3  # three sources were pasted in

    assert len(a.retrieved) == 3 and len(a.sources) == 3
    assert a.text == "Up to 3 times with exponential backoff [S1]."
    assert [c.number for c in a.citations] == [1]
    assert a.citations[0].chunk["heading_path"][-1] == "4.4 Delivery Tracking"
    assert not a.not_found


@pytest.mark.e5task3
@pytest.mark.parametrize("reply,expected", [
    ("The PRD does not specify this.", True),
    ("The PRD does not specify this. [S1][S2]", True),   # seen from qwen2.5:7b
    ("  the prd does not specify this", True),
    ("No, a Developer cannot view delivery logs [S2].", False),
    ("It does not specify pricing, but templates are versioned [S1].", False),
])
def test_not_found_detection_tolerates_trailing_citations(demo_index, scripted_llm, reply, expected):
    from src.rag import answer

    scripted_llm(reply)
    assert answer(demo_index, "anything?").not_found is expected


@pytest.mark.e5task3
def test_answer_records_invalid_citations(demo_index, scripted_llm):
    from src.rag import answer

    scripted_llm("Something [S9].")
    a = answer(demo_index, "q?", k=2)
    assert a.citations == [] and a.invalid_citations == [9]


# ---------------------------------------------------------------------------
# Answer evaluation logic (no LLM)
# ---------------------------------------------------------------------------


def _ar(case, text, not_found=False, cited=1, invalid=()):
    from src.evaluation import AnswerResult, _has

    missing = tuple(f for f in case.must_include if not _has(text, f))
    return AnswerResult(case, text, not_found, missing, cited, tuple(invalid))


@pytest.mark.e5task3
def test_answer_case_pass_and_fail_reasons():
    from src.evaluation import AnswerCase

    c = AnswerCase("q", ("encrypt", ("3 times", "three times")))
    assert _ar(c, "Encrypted at rest, retried three times [S1]").passed
    assert _ar(c, "Encrypted [S1]").problem == "missing: 3 times/three times"
    assert _ar(c, "Encrypted, 3 times", cited=0).problem == "no citations"
    assert _ar(c, "Encrypted, 3 times [S9]", invalid=(9,)).problem == "invalid citations: [S9]"
    assert _ar(c, "The PRD does not specify this.", not_found=True).problem.startswith("said NOT_FOUND")


@pytest.mark.e5task3
def test_unanswerable_case_passes_only_on_not_found():
    from src.evaluation import AnswerCase

    c = AnswerCase("pricing?", expect_not_found=True)
    assert _ar(c, "The PRD does not specify this.", not_found=True, cited=0).passed
    assert "hallucination" in _ar(c, "It costs $5 [S1]").problem


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@pytest.fixture
def run_cli(tmp_path, monkeypatch, capsys):
    import main
    from src.indexing import build_index

    monkeypatch.setitem(main.STORES, "numpy", lambda pdf, **kw: build_index(pdf, cache_dir=tmp_path, **kw))

    def run(*argv):
        monkeypatch.setattr("sys.argv", ["main.py", DEMO_PDF, *argv])
        main.main()
        return capsys.readouterr()

    return run


@pytest.mark.e5task3
def test_cli_ask_prints_answer_and_cited_sources(run_cli, scripted_llm):
    scripted_llm("Up to 3 times [S1].")
    out = run_cli("--ask", "How many times is a failed notification retried?").out
    assert "A: Up to 3 times [S1]." in out
    assert "  [S1] 4. Functional Requirements > 4.4 Delivery Tracking (p2)" in out
    assert "not cited" not in out


@pytest.mark.e5task3
def test_cli_full_lists_uncited_sources_and_flags_invalid(run_cli, scripted_llm):
    scripted_llm("Answer [S1] [S8].")
    out = run_cli("--ask", "How many times is a failed notification retried?", "--full").out
    assert out.count("not cited)") == 3
    assert "warning: cites sources that don't exist: [S8]" in out


@pytest.mark.e5task3
def test_cli_llm_error_is_one_clean_line_and_exit_1(run_cli, monkeypatch, capsys):
    import src.rag as rag
    from src.llm import LLMError

    def broken(*a, **kw):
        raise LLMError("Can't reach Ollama. Start it with `ollama serve`.")

    monkeypatch.setattr(rag, "chat", broken)
    with pytest.raises(SystemExit) as exc:
        run_cli("--ask", "anything?")
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "error: Can't reach Ollama" in err and "Traceback" not in err


@pytest.mark.e5task3
def test_cli_retrieval_only_skips_the_llm(run_cli, monkeypatch):
    import src.rag as rag

    monkeypatch.setattr(rag, "chat", lambda *a, **kw: pytest.fail("LLM must not be called"))
    out = run_cli("--ask", "Who can manage templates?", "--retrieval-only").out
    assert "  1. 0." in out and "A:" not in out


# ---------------------------------------------------------------------------
# Real model (Ollama)
# ---------------------------------------------------------------------------


@pytest.mark.e5task3
@pytest.mark.ollama
@needs_ollama
def test_real_answer_is_grounded_and_cited(demo_index):
    from src.rag import answer

    a = answer(demo_index, "What's the uptime requirement?")
    assert "99.9%" in a.text
    assert a.citations and not a.invalid_citations
    assert any(c.chunk["heading_path"][-1] == "6. Non-Functional Requirements" for c in a.citations)


@pytest.mark.e5task3
@pytest.mark.ollama
@needs_ollama
def test_real_answer_eval_meets_baseline(demo_index):
    """qwen2.5:7b history: 13/15 at Task 3 -> 17/18 after Task 4 guardrails.
      - fixed: "Can a Developer view delivery logs?" (tables shown as records)
      - known: "Is there an in-app inbox?" needs inbox ~ "notification center UI",
        a synonym the 7B model doesn't bridge
    Every unanswerable question must be declined: a hallucination is the worst failure."""
    from src.evaluation import DEMO_ANSWER_CASES, evaluate_answers

    results = evaluate_answers(demo_index, DEMO_ANSWER_CASES)
    answerable = [r for r in results if not r.case.expect_not_found]
    unanswerable = [r for r in results if r.case.expect_not_found]
    assert all(r.passed for r in unanswerable), [r.case.question for r in unanswerable if not r.passed]
    # Ratcheted after Task 4 (17/18): only the documented "inbox" synonym case may fail.
    failing = [r.case.question for r in answerable if not r.passed]
    assert set(failing) <= {"Is there an in-app inbox?"}, failing


# ---------------------------------------------------------------------------
# Epic 5, Task 4: guardrails in code
# ---------------------------------------------------------------------------


@pytest.mark.e5task4
def test_not_found_reply_is_normalised_and_cites_nothing(demo_index, scripted_llm):
    from src.prompt import NOT_FOUND
    from src.rag import answer

    scripted_llm("The PRD does not specify this. [S1][S2][S3]")
    a = answer(demo_index, "Which cloud provider is used?")
    assert a.text == NOT_FOUND
    assert a.citations == [] and a.invalid_citations == []
    assert a.llm.text.endswith("[S1][S2][S3]")  # raw reply kept for debugging
    assert a.not_found and not a.grounded


@pytest.mark.e5task4
def test_empty_retrieval_returns_not_found_without_calling_the_llm(monkeypatch):
    import src.rag as rag
    from src.prompt import NOT_FOUND
    from src.vector_store import NumpyVectorStore

    monkeypatch.setattr(rag, "chat", lambda *a, **kw: pytest.fail("LLM must not be called"))
    a = rag.answer(NumpyVectorStore(), "anything?")
    assert a.text == NOT_FOUND and a.llm is None and a.sources == []


@pytest.mark.e5task4
@pytest.mark.parametrize("reply,grounded", [
    ("Up to 3 times [S1].", True),
    ("Up to 3 times.", False),             # no citation: nothing to check
    ("Up to 3 times [S1][S9].", False),    # one invented citation
])
def test_grounded_requires_real_citations(demo_index, scripted_llm, reply, grounded):
    from src.rag import answer

    scripted_llm(reply)
    assert answer(demo_index, "How many retries?").grounded is grounded


@pytest.mark.e5task4
def test_cli_not_found_shows_no_sources(run_cli, scripted_llm):
    scripted_llm("The PRD does not specify this. [S1][S2]")
    out = run_cli("--ask", "Which cloud provider is used?").out
    assert "A: The PRD does not specify this.\n" in out
    assert "(no answer in the PRD - nothing to cite)" in out
    assert "Sources:" not in out


@pytest.mark.e5task4
def test_cli_warns_on_uncited_answer(run_cli, scripted_llm):
    scripted_llm("It uses AWS.")
    out = run_cli("--ask", "Which cloud provider is used?").out
    assert "warning: this answer cites no valid source" in out


@pytest.mark.e5task4
def test_cli_grounded_answer_has_no_warning(run_cli, scripted_llm):
    scripted_llm("Up to 3 times [S1].")
    out = run_cli("--ask", "How many times is a failed notification retried?").out
    assert "warning" not in out


@pytest.mark.e5task4
@pytest.mark.ollama
@needs_ollama
def test_real_model_reads_the_role_table_correctly(demo_index):
    """The Task 3 cited hallucination ("No") is fixed by records in the prompt."""
    from src.rag import answer

    a = answer(demo_index, "Can a Developer view delivery logs?")
    assert a.text.lower().startswith("yes") and a.grounded
    assert any(c.chunk["heading_path"][-1] == "3.1 Role Permissions" for c in a.citations)


@pytest.mark.e5task4
@pytest.mark.ollama
@needs_ollama
@pytest.mark.parametrize("question", [
    "Will there be a notification center in the app?",
    "Can push notifications include images or video?",
])
def test_real_model_answers_out_of_scope_instead_of_not_found(demo_index, question):
    from src.rag import answer

    a = answer(demo_index, question)
    assert not a.not_found and a.grounded
    assert any(p in a.text.lower() for p in ("out of scope", "not in this version", "not included"))


# ---------------------------------------------------------------------------
# Hedged declines (found evaluating the rental PRD)
# ---------------------------------------------------------------------------


@pytest.mark.e5task4
def test_hedged_decline_keeps_its_explanation_and_citations(demo_index, scripted_llm):
    from src.prompt import NOT_FOUND
    from src.rag import answer

    reply = f"{NOT_FOUND} [S1] mentions a success-based brokerage fee but does not provide the percentage."
    scripted_llm(reply)
    a = answer(demo_index, "What percentage is the brokerage fee?")
    assert a.text == reply                      # not discarded any more
    assert a.not_found and a.hedged and not a.grounded
    assert [c.number for c in a.citations] == [1]


@pytest.mark.e5task4
@pytest.mark.parametrize("reply", [
    "The PRD does not specify this.",
    "The PRD does not specify this. [S1][S2][S3]",
    "The PRD does not specify this. [S1], [S2].",
])
def test_bare_decline_with_stray_citations_is_still_normalised(demo_index, scripted_llm, reply):
    from src.prompt import NOT_FOUND
    from src.rag import answer

    scripted_llm(reply)
    a = answer(demo_index, "q?")
    assert a.text == NOT_FOUND and a.citations == [] and not a.hedged


@pytest.mark.e5task4
def test_cli_hedged_answer_shows_sources_with_a_note(run_cli, scripted_llm):
    scripted_llm("The PRD does not specify this. [S1] mentions retries but not their timing.")
    out = run_cli("--ask", "When are retries scheduled?").out
    assert "(the PRD doesn't answer this directly - the sources below show what it does say)" in out
    assert "Sources:\n  [S1] " in out


@pytest.mark.e5task4
def test_cli_hedged_answer_without_citations_has_no_dangling_reference(run_cli, scripted_llm):
    scripted_llm("The PRD does not specify this. It only covers delivery statuses.")
    out = run_cli("--ask", "When are retries scheduled?").out
    assert "(the PRD doesn't answer this directly)" in out and "Sources:" not in out


# ---------------------------------------------------------------------------
# Second evaluation set: the rental PRD (local file; skipped if absent)
# ---------------------------------------------------------------------------

RENTAL_PDF = "./data/raw/Rental_Marketplace_App.pdf"
needs_rental = pytest.mark.skipif(not __import__("os").path.exists(RENTAL_PDF),
                                  reason="data/raw/Rental_Marketplace_App.pdf not present (PDFs are gitignored)")


@pytest.fixture(scope="module")
def rental_index(tmp_path_factory):
    from src.indexing import build_index

    return build_index(RENTAL_PDF, cache_dir=tmp_path_factory.mktemp("rental"))


@pytest.mark.e5task4
@needs_rental
def test_rental_retrieval_meets_baseline(rental_index):
    """Baseline at k=4: 17/22 in the top 4. Known misses: agents~brokers,
    the rental-houses half of the revenue question, "decided before building",
    map view (Phase 2), monthly rent (Out of Scope)."""
    from src.evaluation import RENTAL_CASES, evaluate, hit_at

    results = evaluate(rental_index, RENTAL_CASES)
    assert hit_at(results, 4) >= 17 / 22


@pytest.mark.e5task4
@pytest.mark.ollama
@needs_rental
@needs_ollama
def test_rental_answer_eval_meets_baseline(rental_index):
    """qwen2.5:7b on the rental PRD: 8/21 answerable originally, 9/21 with the
    partial-answer/later-phase rules. Most failures are the 7B model declining
    answers that need a small inference ("no email/password" -> "No"); see
    the Epic 5 notes. The traps must always be declined."""
    from src.evaluation import RENTAL_ANSWER_CASES, evaluate_answers

    results = evaluate_answers(rental_index, RENTAL_ANSWER_CASES)
    answerable = [r for r in results if not r.case.expect_not_found]
    traps = [r for r in results if r.case.expect_not_found]
    assert all(r.passed for r in traps), [r.case.question for r in traps if not r.passed]
    assert sum(r.passed for r in answerable) >= 9
