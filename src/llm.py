"""LLM call wrapper: chat messages -> the model's reply, via a local Ollama server.

Ollama runs open-weight models (here qwen2.5:7b) on this machine and serves
them over HTTP at localhost:11434. The official `ollama` package wraps that
API; this module wraps the package so the rest of the pipeline gets:
  - settings suited to RAG (deterministic, explicit context window),
  - plain errors that say how to fix the problem,
  - warnings when something was silently cut off.

Model and host can be overridden with the PRD_RAG_MODEL and OLLAMA_HOST
environment variables, e.g.  PRD_RAG_MODEL=llama3.2:3b uv run python main.py
"""

import logging
import os
import time
from dataclasses import dataclass
from functools import lru_cache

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
