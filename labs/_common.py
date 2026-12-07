"""Shared helpers for the labs: printing steps, picking the PDF, checking the LLM.

The labs only CALL the project's real functions (src/...), so what you see
is exactly what the CLI and the Streamlit app do. Nothing here is pipeline
logic - just presentation.
"""

import argparse
import logging
import os
import sys
import textwrap
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)                         # data/raw/... paths and caches resolve from the project root
sys.path.insert(0, str(ROOT))          # so `import src.something` works when run as a script
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # use the cached embedding model, no network check
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # no download/loading bars in lab output
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TQDM_DISABLE", "1")
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.ERROR)  # hide library chatter; the labs print what matters

DEMO_PDF = "data/raw/demo_prd.pdf"
WIDTH = 92


def parser(description: str, pdf: bool = True) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    if pdf:
        p.add_argument("pdf", nargs="?", default=DEMO_PDF,
                       help=f"PDF to explore (default: {DEMO_PDF})")
    return p


def check_pdf(path: str) -> str:
    if not Path(path).exists():
        sys.exit(f"PDF not found: {path}\nPut it in data/raw/ or pass a path, e.g. "
                 f"uv run python {sys.argv[0]} data/raw/demo_prd.pdf")
    return path


def title(text: str) -> None:
    print("\n" + "=" * WIDTH + f"\n{text}\n" + "=" * WIDTH)


def step(number: int, heading: str, why: str) -> None:
    """A numbered step: what we're about to do, and in one line why it matters."""
    print(f"\n--- Step {number}: {heading} " + "-" * max(0, WIDTH - 12 - len(heading)))
    for line in textwrap.wrap(why, WIDTH - 4):
        print(f"  {line}")
    print()


def show(text: str, indent: int = 4, limit: int | None = None) -> None:
    """Print text indented (optionally truncated), keeping line breaks."""
    text = str(text)
    if limit is not None and len(text) > limit:
        text = text[:limit] + " ..."
    for line in text.splitlines() or [""]:
        print(" " * indent + line)


def note(text: str) -> None:
    for line in textwrap.wrap(text, WIDTH - 6):
        print(f"  >> {line}")


def llm_available(model: str | None = None) -> str | None:
    """None if the LLM answers; otherwise the error message (e.g. 'start Ollama')."""
    from src.llm import DEFAULT_MODEL, LLMError, chat

    try:
        chat([{"role": "user", "content": "Reply with OK."}], model=model or DEFAULT_MODEL, max_tokens=8)
    except LLMError as e:
        return str(e)
    return None


def require_llm(model: str | None = None) -> None:
    """Stop the lab with a clear message (not a traceback) if the LLM isn't reachable."""
    problem = llm_available(model)
    if problem:
        print(f"\nThis lab needs the LLM, and it isn't reachable:\n  {problem}")
        print("Then run the lab again.")
        sys.exit(1)
