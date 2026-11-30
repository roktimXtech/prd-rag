"""Helpers for the Streamlit app (app.py) - plain Python, no Streamlit import.

Keeping the logic here means it's unit-testable without a browser, and
app.py stays a thin layout script.
"""

import re
from pathlib import Path

from src.display import location
from src.rag import Answer
from src.schema import Schema, Table

RAW_DIR = Path("data/raw")
MAX_UPLOAD_MB = 25


def list_pdfs(directory: Path = RAW_DIR) -> list[Path]:
    """PDFs available to chat with, sorted by name."""
    return sorted(p for p in directory.glob("*.pdf") if p.is_file())


def safe_pdf_name(filename: str) -> str:
    """A safe file name for an uploaded PDF.

    Uploaded names are user input: drop any directory parts ("../../x.pdf"),
    replace odd characters, and insist on a .pdf extension.
    """
    name = Path(filename).name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip("._-") or "upload"
    if Path(name).suffix.lower() != ".pdf":
        raise ValueError(f"{filename!r} is not a .pdf file")
    return f"{stem[:100]}.pdf"


def save_upload(filename: str, data: bytes, directory: Path = RAW_DIR) -> Path:
    """Save an uploaded PDF into the raw-data folder and return its path."""
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"file is larger than {MAX_UPLOAD_MB} MB")
    if not data.startswith(b"%PDF"):
        raise ValueError("file doesn't look like a PDF (missing %PDF header)")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / safe_pdf_name(filename)
    path.write_bytes(data)
    return path


def answer_status(a: Answer) -> tuple[str, str] | None:
    """A (level, message) note to show under an answer, or None.

    level is "info" (not in the PRD) or "warning" (unverifiable answer).
    """
    if a.hedged:
        return "info", "The PRD doesn't answer this directly" + (
            " - the cited sources show what it does say." if a.citations else ".")
    if a.not_found:
        return "info", "No answer in the PRD - nothing to cite."
    if not a.grounded:
        return "warning", "This answer cites no valid source, so it may not come from the PRD."
    if a.invalid_citations:
        return "warning", "Cites sources that don't exist: " + ", ".join(f"[S{n}]" for n in a.invalid_citations)
    return None


def cited_sources(a: Answer) -> list[tuple[str, str]]:
    """(label, full text) for each cited source, e.g. ('[S1] 6. NFR (p5)', '...')."""
    return [(f"[S{c.number}] {location(c.chunk)}", c.chunk["text"]) for c in a.citations]


def uncited_sources(a: Answer) -> list[str]:
    """Labels of sources the model was shown but didn't cite."""
    cited = {c.number for c in a.citations}
    return [f"[S{n}] {location(chunk)}" for n, chunk in enumerate(a.sources, start=1) if n not in cited]


def table_rows(table: Table) -> list[dict[str, str]]:
    """One row per field, ready for st.dataframe."""
    fks = {r.field: f"{r.references_table}.{r.references_field}" for r in table.relationships}
    return [
        {
            "field": f.name,
            "type": f.type + (f" ({', '.join(f.enum_values)})" if f.enum_values else ""),
            "key": "PK" if f.primary_key else ("FK -> " + fks[f.name] if f.name in fks else ""),
            "nullable": "yes" if f.nullable else "",
            "description": f.description,
        }
        for f in table.fields
    ]


def schema_summary(schema: Schema) -> str:
    fields = sum(len(t.fields) for t in schema.tables)
    rels = sum(len(t.relationships) for t in schema.tables)
    return f"{len(schema.tables)} tables, {fields} fields, {rels} relationships"
