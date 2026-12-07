"""LLM call wrapper: chat messages -> the model's reply, via a local Ollama server.

Ollama runs open-weight models (here qwen2.5:7b) on this machine and serves
them over HTTP at localhost:11434. The official `ollama` package wraps that
API; this module wraps the package so the rest of the pipeline gets:
  - settings suited to RAG (deterministic, explicit context window),
  - plain errors that say how to fix the problem,
  - warnings when something was silently cut off.

Model and host can be overridden with the PRD_RAG_MODEL and OLLAMA_HOST
environment variables, e.g.  PRD_RAG_MODEL=llama3.2:3b uv run python main.py

Gemini (hosted by Google) is also supported: any model name starting with
"gemini" (e.g. PRD_RAG_MODEL=gemini-2.5-flash, or --model gemini-2.5-flash)
is sent to the Gemini API instead of Ollama. The API key is read from
GEMINI_API_KEY (environment or the project's .env file). Note this sends your
prompt - including PRD excerpts - to Google; Ollama keeps everything local.
"""

import logging
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import httpx  # already installed as a dependency of `ollama`
import ollama

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.environ.get("PRD_RAG_MODEL", "qwen2.5:7b")
DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

# Context window in tokens. Ollama's default is small, and a prompt longer
# than the window is truncated WITHOUT an error - the model just never sees
# part of it. Our prompts are ~600 tokens; 8192 leaves room for bigger k or
# longer chunks, and fits comfortably in 16 GB RAM for a 7B model.
DEFAULT_NUM_CTX = 8192

# Cap on generated tokens: plenty for a grounded answer, and stops a model
# that starts rambling from running for minutes.
DEFAULT_MAX_TOKENS = 512

# The first call after a while loads the model into memory (~5 s here);
# generation on a laptop CPU/GPU can take tens of seconds for long answers.
DEFAULT_TIMEOUT_S = 120.0


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


# Gemini models offered in the UI dropdown (free-tier friendly Flash-Lite first).
GEMINI_MODELS = ["gemini-3.1-flash-lite"]


def installed_ollama_models(host: str = DEFAULT_HOST) -> list[str]:
    """Names of models downloaded in Ollama; [] if the server isn't reachable."""
    try:
        return [m.model for m in get_client(host, 3.0).list().models]
    except Exception:
        return []


class LLMError(RuntimeError):
    """The LLM call failed; the message says what to do about it."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int      # what the model actually read
    completion_tokens: int  # what it generated
    seconds: float          # wall-clock time for the call
    done_reason: str        # "stop" = finished naturally, "length" = hit max_tokens


@lru_cache(maxsize=4)
def get_client(host: str = DEFAULT_HOST, timeout: float = DEFAULT_TIMEOUT_S) -> ollama.Client:
    """One reusable HTTP client per host (keeps the connection open between calls)."""
    return ollama.Client(host=host, timeout=timeout)


def chat(
    messages: list[dict[str, str]],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    num_ctx: int = DEFAULT_NUM_CTX,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    host: str = DEFAULT_HOST,
    format: dict | str | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> LLMResponse:
    """Send chat messages to the model and return its reply.

    temperature=0 makes the model always pick its most likely next token:
    no creative variation, so the same question gets the same answer. That's
    what we want for answering from a document - and it makes tests possible.

    format: a JSON Schema dict constrains the reply to JSON of that shape
    (Ollama "structured outputs"); "json" asks for any valid JSON.
    timeout: seconds; long structured outputs need far more than a Q&A reply.
    """
    if not messages:
        raise ValueError("messages is empty")

    if is_gemini(model):
        return _chat_gemini(messages, model, temperature, max_tokens, format, timeout)

    start = time.perf_counter()
    try:
        response = get_client(host, timeout).chat(
            model=model,
            messages=messages,
            format=format,
            options={
                "temperature": temperature,
                "seed": 42,           # belt and braces for reproducibility
                "num_ctx": num_ctx,
                "num_predict": max_tokens,
            },
        )
    except ConnectionError as e:
        raise LLMError(
            f"Can't reach Ollama at {host}. Start it with `ollama serve` "
            f"(or open the Ollama app), then retry."
        ) from e
    except ollama.ResponseError as e:
        if e.status_code == 404:
            raise LLMError(f"Model {model!r} isn't downloaded. Run: ollama pull {model}") from e
        raise LLMError(f"Ollama returned an error ({e.status_code}): {e.error}") from e

    result = LLMResponse(
        text=(response.message.content or "").strip(),
        model=response.model or model,
        prompt_tokens=response.prompt_eval_count or 0,
        completion_tokens=response.eval_count or 0,
        seconds=time.perf_counter() - start,
        done_reason=response.done_reason or "",
    )

    if result.prompt_tokens >= num_ctx:
        logger.warning(
            "Prompt filled the whole %d-token context window; Ollama may have "
            "dropped part of it. Raise num_ctx or send fewer/shorter sources.", num_ctx,
        )
    if result.done_reason == "length":
        logger.warning("Answer was cut off at max_tokens=%d.", max_tokens)
    logger.info(
        "LLM %s: %d prompt + %d completion tokens in %.1fs",
        result.model, result.prompt_tokens, result.completion_tokens, result.seconds,
    )
    return result


# ---------------------------------------------------------------------------
# Gemini backend (plain HTTPS call to Google's REST API; no extra SDK)
# ---------------------------------------------------------------------------


def is_gemini(model: str) -> bool:
    return model.lower().startswith("gemini")


def _gemini_api_key() -> str:
    """GEMINI_API_KEY from the environment, else from the project's .env file.

    Names are matched case-insensitively because the .env may say gemini_api_key.
    """
    for name in ("GEMINI_API_KEY", "gemini_api_key", "GOOGLE_API_KEY"):
        if os.environ.get(name):
            return os.environ[name]
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip().lower() in ("gemini_api_key", "google_api_key"):
                return value.strip().strip("\"'")
    raise LLMError("No Gemini API key found. Add GEMINI_API_KEY=... to .env or the environment.")


def _chat_gemini(messages, model, temperature, max_tokens, format, timeout) -> LLMResponse:
    """Same contract as the Ollama path: messages in, LLMResponse out."""
    # Gemini takes system text separately and calls the assistant role "model".
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
        for m in messages if m["role"] != "system"
    ]
    config: dict = {"temperature": temperature, "maxOutputTokens": max_tokens, "seed": 42}
    if format:
        config["responseMimeType"] = "application/json"
        if isinstance(format, dict):  # a JSON Schema, as with Ollama structured outputs
            config["responseJsonSchema"] = format
    body: dict = {"contents": contents, "generationConfig": config}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}

    start = time.perf_counter()
    # Free tier: 429 (per-minute limit) and 503 (busy) are usually transient,
    # so retry a couple of times with a growing pause before giving up.
    for attempt in range(3):
        try:
            r = httpx.post(GEMINI_URL.format(model=model), json=body, timeout=timeout,
                           headers={"x-goog-api-key": _gemini_api_key()})
        except httpx.HTTPError as e:
            raise LLMError(f"Can't reach the Gemini API ({type(e).__name__}). Check your network.") from e
        if r.status_code not in (429, 503) or attempt == 2:
            break
        wait = 5 * (attempt + 1)
        logger.warning("Gemini returned %d; retrying in %ds.", r.status_code, wait)
        time.sleep(wait)
    if r.status_code != 200:
        try:
            detail = r.json()["error"]["message"]
        except Exception:
            detail = r.text[:200]
        hint = {400: " (bad request or invalid API key)", 403: " (key not allowed)",
                404: f" (is {model!r} a valid Gemini model name?)",
                429: " (rate limit or quota hit; wait and retry)"}.get(r.status_code, "")
        raise LLMError(f"Gemini returned an error ({r.status_code}){hint}: {detail}")

    data = r.json()
    candidate = (data.get("candidates") or [{}])[0]
    parts = candidate.get("content", {}).get("parts", [])
    usage = data.get("usageMetadata", {})
    finish = candidate.get("finishReason", "")
    result = LLMResponse(
        text="".join(p.get("text", "") for p in parts if not p.get("thought")).strip(),
        model=data.get("modelVersion") or model,
        prompt_tokens=usage.get("promptTokenCount", 0),
        # Gemini "thinking" tokens are billed and count toward maxOutputTokens
        completion_tokens=usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0),
        seconds=time.perf_counter() - start,
        done_reason="length" if finish == "MAX_TOKENS" else "stop" if finish == "STOP" else finish.lower(),
    )
    if result.done_reason == "length":
        logger.warning("Answer was cut off at max_tokens=%d (Gemini thinking tokens count "
                       "toward this limit; raise it if the answer is empty).", max_tokens)
    elif not result.text:
        raise LLMError(f"Gemini returned no text (finishReason={finish!r}); the prompt may have been blocked.")
    logger.info("LLM %s: %d prompt + %d completion tokens in %.1fs",
                result.model, result.prompt_tokens, result.completion_tokens, result.seconds)
    return result
