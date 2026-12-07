"""Smoke tests for the learning labs (labs/*.py).

Each lab runs as a separate process, exactly as a learner would run it. Labs
02-05 need no LLM; 01, 06 and 07 are run with Ollama deliberately unreachable
to check they explain the problem instead of crashing. (Their LLM steps are
exercised by hand - see labs/README.md.)
Run with:  uv run pytest tests/test_labs.py -v
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NO_OLLAMA = {"OLLAMA_HOST": "http://localhost:9"}  # a closed port: "server not running"


def run_lab(name, *args, env=None):
    full_env = {**os.environ, "HF_HUB_OFFLINE": "1", **(env or {})}
    proc = subprocess.run([sys.executable, str(ROOT / "labs" / name), *args],
                          cwd=ROOT, env=full_env, capture_output=True, text=True, timeout=300)
    return proc.returncode, proc.stdout, proc.stderr


@pytest.mark.labs
@pytest.mark.parametrize("name,steps,expect", [
    ("02_ingestion.py", 6, "Next: Lab 03"),
    ("03_chunking.py", 6, "Next: Lab 04"),
    ("04_embeddings.py", 4, "Next: Lab 05"),
    ("05_retrieval.py", 5, "Next: Lab 06"),
])
def test_offline_labs_run_every_step(name, steps, expect):
    code, out, err = run_lab(name)
    assert code == 0, err[-2000:]
    assert "Traceback" not in err
    for n in range(1, steps + 1):
        assert f"--- Step {n}:" in out, f"step {n} missing from {name}"
    assert expect in out


@pytest.mark.labs
def test_lab_02_flags_extraction_problems_on_a_real_document():
    pdf = ROOT / "data/raw/Tooth_Truth_SoW_5.0.pdf"
    if not pdf.exists():
        pytest.skip("Tooth Truth SoW not present (PDFs are gitignored)")
    code, out, _ = run_lab("02_ingestion.py", str(pdf.relative_to(ROOT)))
    assert code == 0
    assert "page numbers kept as text blocks: 0" not in out


@pytest.mark.labs
def test_lab_04_hand_computed_cosine_matches_the_project():
    code, out, _ = run_lab("04_embeddings.py")
    assert code == 0
    lines = {line.split("=")[0].strip(): line.split("=")[-1].strip()
             for line in out.splitlines() if line.strip().startswith(("cosine by hand", "project's function"))}
    assert lines["cosine by hand"] == lines["project's function"]


@pytest.mark.labs
@pytest.mark.parametrize("name", ["01_llm_basics.py", "06_prompt_and_answer.py"])
def test_llm_labs_explain_a_missing_server_instead_of_crashing(name):
    code, out, err = run_lab(name, env=NO_OLLAMA)
    assert code == 1
    assert "This lab needs the LLM, and it isn't reachable" in out
    assert "ollama serve" in out
    assert "Traceback" not in err


@pytest.mark.labs
def test_lab_07_runs_its_offline_steps_without_the_llm():
    code, out, err = run_lab("07_evaluation.py", env=NO_OLLAMA)
    assert code == 0, err[-2000:]
    assert "hit@1" in out and "skipped: Can't reach Ollama" in out
    assert "User has no primary key" in out           # structured-output step still runs
    assert "tracing a bad answer" in out.lower()


@pytest.mark.labs
def test_missing_pdf_is_a_clear_message():
    code, _, err = run_lab("03_chunking.py", "data/raw/nope.pdf")
    assert code != 0 and "PDF not found: data/raw/nope.pdf" in err
