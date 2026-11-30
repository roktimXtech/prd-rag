"""Tests for the Ollama LLM wrapper (Epic 5, Task 2).

Unit tests use a fake client (no server needed). Tests marked `ollama` call
the real local server and are skipped automatically when it isn't running.
Run with:  uv run pytest tests/test_llm.py -v
"""

import logging

import ollama
import pytest

MESSAGES = [{"role": "user", "content": "hi"}]


def _ollama_available(model="qwen2.5:7b"):
    try:
        names = [m.model for m in ollama.Client(timeout=3).list().models]
    except Exception:
        return False
    return model in names


needs_ollama = pytest.mark.skipif(
    not _ollama_available(), reason="Ollama server with qwen2.5:7b not available"
)


class FakeClient:
    """Stands in for ollama.Client: records calls, returns or raises what it's told."""

    def __init__(self, reply="Hello.", done_reason="stop", prompt_tokens=10, raise_exc=None):
        self.calls = []
        self.reply, self.done_reason, self.prompt_tokens = reply, done_reason, prompt_tokens
        self.raise_exc = raise_exc

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if self.raise_exc:
            raise self.raise_exc
        return ollama.ChatResponse(
            model=kwargs["model"],
            message=ollama.Message(role="assistant", content=f"  {self.reply}\n"),
            done=True,
            done_reason=self.done_reason,
            prompt_eval_count=self.prompt_tokens,
            eval_count=3,
        )


@pytest.fixture
def fake(monkeypatch):
    import src.llm as llm

    def install(**kw):
        client = FakeClient(**kw)
        monkeypatch.setattr(llm, "get_client", lambda host=None, timeout=None: client)
        return client

    return install


# ---------------------------------------------------------------------------
# Unit tests (fake client)
# ---------------------------------------------------------------------------


@pytest.mark.e5task2
def test_chat_returns_trimmed_text_and_token_counts(fake):
    from src.llm import chat

    fake(reply="Hello.", prompt_tokens=42)
    r = chat(MESSAGES)
    assert r.text == "Hello."
    assert (r.prompt_tokens, r.completion_tokens, r.done_reason) == (42, 3, "stop")
    assert r.seconds >= 0


@pytest.mark.e5task2
def test_rag_friendly_options_are_sent(fake):
    from src.llm import DEFAULT_MAX_TOKENS, DEFAULT_MODEL, DEFAULT_NUM_CTX, chat

    client = fake()
    chat(MESSAGES)
    (call,) = client.calls
    assert call["model"] == DEFAULT_MODEL
    assert call["messages"] == MESSAGES
    assert call["options"] == {
        "temperature": 0.0, "seed": 42, "num_ctx": DEFAULT_NUM_CTX, "num_predict": DEFAULT_MAX_TOKENS,
    }


@pytest.mark.e5task2
def test_overrides_are_passed_through(fake):
    from src.llm import chat

    client = fake()
    chat(MESSAGES, model="llama3.2:3b", temperature=0.7, num_ctx=4096, max_tokens=64)
    call = client.calls[0]
    assert call["model"] == "llama3.2:3b"
    assert call["options"]["temperature"] == 0.7
    assert (call["options"]["num_ctx"], call["options"]["num_predict"]) == (4096, 64)


@pytest.mark.e5task2
def test_empty_messages_rejected():
    from src.llm import chat

    with pytest.raises(ValueError, match="empty"):
        chat([])


@pytest.mark.e5task2
def test_server_down_gives_actionable_error(fake):
    from src.llm import LLMError, chat

    fake(raise_exc=ConnectionError("Failed to connect"))
    with pytest.raises(LLMError, match="ollama serve"):
        chat(MESSAGES)


@pytest.mark.e5task2
def test_missing_model_tells_you_to_pull_it(fake):
    from src.llm import LLMError, chat

    fake(raise_exc=ollama.ResponseError("model 'x' not found", 404))
    with pytest.raises(LLMError, match="ollama pull nope:1b"):
        chat(MESSAGES, model="nope:1b")


@pytest.mark.e5task2
def test_other_server_errors_are_wrapped(fake):
    from src.llm import LLMError, chat

    fake(raise_exc=ollama.ResponseError("out of memory", 500))
    with pytest.raises(LLMError, match=r"\(500\): out of memory"):
        chat(MESSAGES)


@pytest.mark.e5task2
def test_warns_when_prompt_fills_the_context_window(fake, caplog):
    from src.llm import chat

    fake(prompt_tokens=4096)
    with caplog.at_level(logging.WARNING):
        chat(MESSAGES, num_ctx=4096)
    assert any("context window" in r.getMessage() for r in caplog.records)


@pytest.mark.e5task2
def test_warns_when_answer_is_cut_off(fake, caplog):
    from src.llm import chat

    fake(done_reason="length")
    with caplog.at_level(logging.WARNING):
        chat(MESSAGES)
    assert any("cut off" in r.getMessage() for r in caplog.records)


@pytest.mark.e5task2
def test_normal_call_logs_no_warnings(fake, caplog):
    from src.llm import chat

    fake()
    with caplog.at_level(logging.WARNING):
        chat(MESSAGES)
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


@pytest.mark.e5task2
def test_client_is_reused_per_host():
    from src.llm import get_client

    assert get_client("http://localhost:11434") is get_client("http://localhost:11434")


# ---------------------------------------------------------------------------
# Integration tests (real Ollama)
# ---------------------------------------------------------------------------


@pytest.mark.e5task2
@pytest.mark.ollama
@needs_ollama
def test_real_model_follows_a_simple_instruction():
    from src.llm import chat

    r = chat([{"role": "user", "content": "Reply with exactly the word OK and nothing else."}])
    assert r.text.strip(".").upper() == "OK"
    assert r.done_reason == "stop" and r.prompt_tokens > 0


@pytest.mark.e5task2
@pytest.mark.ollama
@needs_ollama
def test_temperature_zero_is_deterministic():
    from src.llm import chat

    msgs = [{"role": "user", "content": "Name three colours, comma-separated."}]
    assert chat(msgs).text == chat(msgs).text


@pytest.mark.e5task2
@pytest.mark.ollama
@needs_ollama
def test_real_missing_model_error():
    from src.llm import LLMError, chat

    with pytest.raises(LLMError, match="ollama pull definitely-not-a-model:1b"):
        chat(MESSAGES, model="definitely-not-a-model:1b")
