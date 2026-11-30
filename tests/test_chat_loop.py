"""Tests for the interactive question loop (Epic 7, Task 1).

Sessions are scripted: `read` returns queued lines, `write` collects output,
and answer() is replaced by a fake, so no model is needed.
Run with:  uv run pytest tests/test_chat_loop.py -v
"""

import pytest

DEMO_PDF = "./data/raw/demo_prd.pdf"


@pytest.fixture(scope="module")
def demo_index(tmp_path_factory):
    from src.indexing import build_index

    return build_index(DEMO_PDF, cache_dir=tmp_path_factory.mktemp("chat"))


def _answer(question, text="Up to 3 times [S1].", cited=True):
    from src.chunking import make_chunk
    from src.llm import LLMResponse
    from src.rag import Answer, Citation

    chunk = make_chunk("demo_prd.pdf", 0, "Failed notifications are retried up to 3 times.", [2],
                       ["4. Functional Requirements", "4.4 Delivery Tracking"])
    citations = [Citation(1, chunk)] if cited else []
    return Answer(question, text, [chunk], citations, [], [], LLMResponse(text, "m", 1, 1, 0.5, "stop"))


@pytest.fixture
def session(demo_index, monkeypatch):
    """session(lines, answer_fn=None) -> (output text, answered count, answer calls)."""
    import src.chat_loop as loop

    def run(lines, answer_fn=None, **kw):
        queue = list(lines)
        out: list[str] = []
        calls: list[dict] = []

        def read(prompt):
            if not queue:
                raise EOFError
            item = queue.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

        def fake_answer(store, question, k, model):
            calls.append({"question": question, "k": k, "model": model})
            return (answer_fn or _answer)(question)

        monkeypatch.setattr(loop, "answer", fake_answer)
        n = loop.run_chat(demo_index, read=read, write=out.append, **kw)
        return "\n".join(out), n, calls

    return run


@pytest.mark.e7task1
def test_question_is_answered_with_cited_source(session):
    out, n, calls = session(["How many retries?"])
    assert n == 1 and calls[0]["question"] == "How many retries?"
    assert "A: Up to 3 times [S1]." in out
    assert "[S1] 4. Functional Requirements > 4.4 Delivery Tracking (p2)" in out
    assert "Q: " not in out  # you just typed it: no echo


@pytest.mark.e7task1
def test_banner_and_goodbye(session):
    out, n, _ = session([])
    assert out.startswith("Ready: 22 chunks indexed, model ")
    assert out.endswith("Bye.") and n == 0


@pytest.mark.e7task1
def test_blank_lines_are_ignored(session):
    _, n, calls = session(["", "   ", "q?"])
    assert n == 1 and len(calls) == 1


@pytest.mark.e7task1
@pytest.mark.parametrize("cmd", ["/quit", "/exit", "/q", "/QUIT"])
def test_quit_commands_stop_before_later_lines(session, cmd):
    _, n, calls = session([cmd, "never asked?"])
    assert n == 0 and calls == []


@pytest.mark.e7task1
@pytest.mark.parametrize("interrupt", [EOFError(), KeyboardInterrupt()])
def test_ctrl_d_and_ctrl_c_at_the_prompt_exit_cleanly(session, interrupt):
    out, _, _ = session(["q?", interrupt, "never asked?"])
    assert out.endswith("Bye.")


@pytest.mark.e7task1
def test_k_command_changes_retrieval_depth(session):
    out, _, calls = session(["/k 2", "q?"])
    assert "Retrieving 2 chunks per question." in out
    assert calls[0]["k"] == 2


@pytest.mark.e7task1
@pytest.mark.parametrize("arg", ["", "0", "21", "two", "-3"])
def test_bad_k_is_rejected_and_k_unchanged(session, arg):
    from src.retrieval import DEFAULT_K

    out, _, calls = session([f"/k {arg}", "q?"])
    assert "Usage: /k N with N between 1 and 20" in out
    assert calls[0]["k"] == DEFAULT_K


@pytest.mark.e7task1
def test_full_toggle_lists_uncited_sources(session):
    from src.chunking import make_chunk

    def with_uncited(q):
        a = _answer(q)
        extra = make_chunk("demo_prd.pdf", 1, "x", [5], ["7. Out of Scope"])
        return type(a)(a.question, a.text, [*a.sources, extra], a.citations, [], [], a.llm)

    out, _, _ = session(["q?", "/full", "q?"], answer_fn=with_uncited)
    assert "Listing uncited sources: on" in out
    assert out.count("(S2 not cited) 7. Out of Scope (p5)") == 1  # only after the toggle


@pytest.mark.e7task1
def test_sources_shows_full_cited_text_of_last_answer(session):
    out, _, _ = session(["/sources", "q?", "/sources"])
    assert "(no answer yet)" in out
    assert "[S1] 4. Functional Requirements > 4.4 Delivery Tracking (p2)\n" \
           "Failed notifications are retried up to 3 times." in out


@pytest.mark.e7task1
def test_sources_after_not_found_answer(session):
    out, _, _ = session(["q?", "/sources"], answer_fn=lambda q: _answer(q, "The PRD does not specify this.", cited=False))
    assert "(the last answer cited no sources)" in out


@pytest.mark.e7task1
def test_unknown_command_hints_at_help(session):
    out, _, calls = session(["/nope"])
    assert "Unknown command /nope. Type /help for commands." in out and calls == []


@pytest.mark.e7task1
def test_help_shows_current_settings(session):
    out, _, _ = session(["/k 3", "/full", "/help"])
    assert "/k N       retrieve N chunks per question (now 3)" in out
    assert "(now on)" in out


@pytest.mark.e7task1
def test_llm_error_is_reported_and_the_loop_continues(session):
    from src.llm import LLMError

    results = iter([LLMError("Can't reach Ollama. Start it with `ollama serve`."), None])

    def flaky(q):
        r = next(results)
        if isinstance(r, Exception):
            raise r
        return _answer(q)

    out, n, calls = session(["first?", "second?"], answer_fn=flaky)
    assert "error: Can't reach Ollama" in out
    assert n == 1 and len(calls) == 2


@pytest.mark.e7task1
def test_ctrl_c_during_an_answer_cancels_only_that_question(session):
    results = iter([KeyboardInterrupt(), None])

    def slow(q):
        r = next(results)
        if r:
            raise r
        return _answer(q)

    out, n, _ = session(["slow?", "next?"], answer_fn=slow)
    assert "(cancelled)" in out and n == 1 and out.endswith("Bye.")


@pytest.mark.e7task1
def test_model_is_passed_through(session):
    _, _, calls = session(["q?"], model="llama3.2:3b")
    assert calls[0]["model"] == "llama3.2:3b"


@pytest.mark.e7task1
def test_warm_up_uses_the_rag_system_prompt(monkeypatch):
    """Same prompt prefix as real questions, so Ollama's prompt cache is warm."""
    import src.chat_loop as loop
    from src.prompt import SYSTEM_PROMPT

    sent = {}
    monkeypatch.setattr(loop, "embed_query", lambda text: None)
    monkeypatch.setattr(loop, "chat", lambda messages, **kw: sent.update(messages=messages, **kw))
    loop.warm_up("m")
    assert sent["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert sent["model"] == "m" and sent["max_tokens"] >= 8  # room to finish, no cut-off warning


# ---------------------------------------------------------------------------
# main.py --chat
# ---------------------------------------------------------------------------


@pytest.fixture
def main_chat(tmp_path, monkeypatch, capsys):
    import main
    from src.indexing import build_index

    monkeypatch.setitem(main.STORES, "numpy", lambda pdf, **kw: build_index(pdf, cache_dir=tmp_path, **kw))

    def run(*argv, warm=lambda model: None, chat=lambda store, **kw: 0):
        monkeypatch.setattr(main, "warm_up", warm)
        monkeypatch.setattr(main, "run_chat", chat)
        monkeypatch.setattr("sys.argv", ["main.py", DEMO_PDF, "--chat", *argv])
        try:
            main.main()
            code = 0
        except SystemExit as e:
            code = e.code
        return code, capsys.readouterr()

    return run


@pytest.mark.e7task1
def test_main_chat_warms_up_then_runs_the_loop_with_options(main_chat):
    seen = {}
    code, out = main_chat("--k", "6", "--model", "x:1b", "--full",
                          warm=lambda model: seen.update(warm=model),
                          chat=lambda store, **kw: seen.update(store=len(store), **kw))
    assert code == 0 and "Loading models..." in out.out
    assert seen == {"warm": "x:1b", "store": 22, "k": 6, "model": "x:1b", "full": True}


@pytest.mark.e7task1
def test_main_chat_exits_cleanly_when_ollama_is_down(main_chat):
    from src.llm import LLMError

    def down(model):
        raise LLMError("Can't reach Ollama at http://localhost:11434. Start it with `ollama serve`.")

    code, out = main_chat(warm=down)
    assert code == 1 and "error: Can't reach Ollama" in out.err and "Traceback" not in out.err


@pytest.mark.e7task1
@pytest.mark.parametrize("extra", [("--ask", "q?"), ("--schema",), ("--chunks",)])
def test_chat_cannot_be_combined_with_other_modes(main_chat, extra):
    code, out = main_chat(*extra)
    assert code == 2 and "choose one of" in out.err


@pytest.mark.e7task1
@pytest.mark.parametrize("k", ["0", "21"])
def test_main_chat_rejects_out_of_range_k(main_chat, k):
    code, out = main_chat("--k", k)
    assert code == 2 and "--k must be between 1 and 20" in out.err
