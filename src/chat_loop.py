"""Interactive question loop over the full RAG pipeline.

    uv run python main.py --chat

Why a loop instead of repeated --ask: the index and both models are loaded
ONCE, so every question after the first is just retrieval (~ms) + generation
(~2 s), not seconds of start-up each time.

Each question is answered independently: there is no conversation memory.
"What about SMS?" after "Which channels are supported?" is retrieved on its
own words. Follow-up questions would need the previous turn folded into the
query (query rewriting) - a deliberate non-goal here.

read/write are parameters (default: input/print) so tests can script a
whole session.
"""

from typing import Callable

from src.display import format_answer, format_cited_text
from src.embeddings import embed_query
from src.llm import DEFAULT_MODEL, LLMError, chat
from src.prompt import SYSTEM_PROMPT
from src.rag import Answer, answer
from src.retrieval import DEFAULT_K
from src.vector_store import VectorStore

PROMPT = "> "
MAX_K = 20

HELP = """Ask anything about the PRD. Commands:
  /k N       retrieve N chunks per question (now {k})
  /full      toggle listing uncited sources too (now {full})
  /sources   full text of the sources the last answer cited
  /help      this help
  /quit      exit (also Ctrl-D)
Ctrl-C while an answer is being generated cancels that question."""


def warm_up(model: str = DEFAULT_MODEL) -> None:
    """Load the embedding model and the LLM now, so the first answer isn't slow.

    - The embedding model loads on first use (~seconds).
    - Ollama loads the LLM into memory on its first request and keeps it.
    - Ollama also caches the work done on a prompt's beginning and reuses it
      for later prompts that start the same way. Every RAG prompt starts with
      the same SYSTEM_PROMPT, so warming up WITH it speeds up the first real
      question (measured on an M2: 5.2 s -> 3.7 s; later questions ~1.5-2 s).
      A generic "say OK" warm-up loads the model but leaves that cache cold.
    The reply limit is generous enough for "OK" to finish normally, so no
    "answer was cut off" warning is logged at start-up.
    """
    embed_query("warm up")
    chat([{"role": "system", "content": SYSTEM_PROMPT},
          {"role": "user", "content": "Reply with exactly: OK"}], model=model, max_tokens=16)


def run_chat(
    store: VectorStore,
    k: int = DEFAULT_K,
    model: str = DEFAULT_MODEL,
    full: bool = False,
    read: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
) -> int:
    """Run the loop until /quit or end of input. Returns how many questions were answered."""
    answered = 0
    last: Answer | None = None
    write(f"Ready: {len(store)} chunks indexed, model {model}. Type /help for commands.")

    while True:
        try:
            line = read(PROMPT).strip()
        except (EOFError, KeyboardInterrupt):
            write("")  # end the prompt line
            break
        if not line:
            continue

        if line.startswith("/"):
            command, _, arg = line.partition(" ")
            command = command.lower()
            if command in ("/quit", "/exit", "/q"):
                break
            elif command == "/help":
                write(HELP.format(k=k, full="on" if full else "off"))
            elif command == "/k":
                k = _parse_k(arg.strip(), k, write)
            elif command == "/full":
                full = not full
                write(f"Listing uncited sources: {'on' if full else 'off'}")
            elif command == "/sources":
                write(format_cited_text(last) if last else "(no answer yet)")
            else:
                write(f"Unknown command {command}. Type /help for commands.")
            continue

        try:
            last = answer(store, line, k, model=model)
        except KeyboardInterrupt:
            write("(cancelled)")
            continue
        except LLMError as e:
            # Keep the loop alive: the server may just need starting.
            write(f"error: {e}")
            continue
        write(format_answer(last, full, show_question=False).rstrip("\n") + "\n")
        answered += 1

    write("Bye.")
    return answered


def _parse_k(arg: str, current: int, write: Callable[[str], None]) -> int:
    if arg.isdigit() and 1 <= int(arg) <= MAX_K:
        write(f"Retrieving {int(arg)} chunks per question.")
        return int(arg)
    write(f"Usage: /k N with N between 1 and {MAX_K} (now {current}).")
    return current
