"""Parse and validate LLM schema output, collecting EVERY problem at once.

Three layers, each catching what the previous can't:

  1. JSON syntax   malformed / truncated / wrapped in ```json fences
  2. Structure     pydantic models: keys, types, names, enum values
  3. Meaning       checks across tables: keys, references, duplicates

Errors make the schema unusable (a foreign key to a table that doesn't
exist); warnings are worth a look but don't block (a composite key).
Every message names the table and field it's about, in plain words, because
the same messages are sent back to the LLM in the repair step - a model can
act on "Template.subject" far better than on "tables.2.fields.3".
"""

import json
import re
from collections import Counter
from dataclasses import dataclass, field

from pydantic import ValidationError

from src.schema import Schema

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


@dataclass(frozen=True)
class ValidationReport:
    schema: Schema | None             # None when JSON or structure was unusable
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.schema is not None and not self.errors


def parse_schema(raw: str) -> ValidationReport:
    """Raw LLM text -> ValidationReport. Never raises on bad input."""
    text = _strip_fences(raw)
    if not text.strip():
        return ValidationReport(None, ["empty output: no JSON at all"])

    # Layer 1: JSON syntax
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        hint = (" - the output looks cut off; it may have hit the token limit"
                if e.pos >= len(text.rstrip()) - 1 else "")
        return ValidationReport(None, [f"malformed JSON at line {e.lineno}, column {e.colno}: {e.msg}{hint}"])

    # Layer 2: structure
    try:
        schema = Schema.model_validate(data)
    except ValidationError as e:
        return ValidationReport(None, [_describe(err, data) for err in e.errors()])

    # Layer 3: meaning
    errors, warnings = check_schema(schema)
    return ValidationReport(schema, errors, warnings)


def check_schema(schema: Schema) -> tuple[list[str], list[str]]:
    """Cross-table checks pydantic can't express. Returns (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []

    for name, n in Counter(t.name for t in schema.tables).items():
        if n > 1:
            errors.append(f"table {name} is defined {n} times")
    tables = {t.name: t for t in schema.tables}

    for t in schema.tables:
        fields = {f.name: f for f in t.fields}
        for name, n in Counter(f.name for f in t.fields).items():
            if n > 1:
                errors.append(f"{t.name}.{name} is defined {n} times")

        keys = [f for f in t.fields if f.primary_key]
        if not keys:
            errors.append(f"{t.name} has no primary key")
        elif len(keys) > 1:
            warnings.append(f"{t.name} has a composite primary key ({', '.join(f.name for f in keys)})")
        for f in keys:
            if f.nullable:
                errors.append(f"{t.name}.{f.name} is a primary key but marked nullable")

        for f in t.fields:
            dupes = [v for v, n in Counter(f.enum_values).items() if n > 1]
            if dupes:
                errors.append(f"{t.name}.{f.name} lists enum value(s) more than once: {', '.join(dupes)}")

        linked = set()
        for r in t.relationships:
            where = f"{t.name}.{r.field} -> {r.references_table}.{r.references_field}"
            # Record the link before any `continue`, so a relationship with a
            # broken target doesn't also trigger "looks like a foreign key".
            if r.field in linked:
                warnings.append(f"{t.name}.{r.field} has more than one relationship")
            linked.add(r.field)
            source = fields.get(r.field)
            target_table = tables.get(r.references_table)
            if source is None:
                errors.append(f"relationship {where}: {t.name} has no field {r.field}")
            if target_table is None:
                errors.append(f"relationship {where}: there is no table {r.references_table}")
                continue
            target = next((f for f in target_table.fields if f.name == r.references_field), None)
            if target is None:
                errors.append(f"relationship {where}: {r.references_table} has no field {r.references_field}")
                continue
            if source is not None and source.type != target.type:
                errors.append(f"relationship {where}: type {source.type} doesn't match {target.type}")
            if not target.primary_key:
                warnings.append(f"relationship {where}: target is not a primary key")

        # Heuristic, so only a warning: "<something>_id" usually is a foreign key.
        for f in t.fields:
            if f.name.endswith("_id") and not f.primary_key and f.name not in linked:
                warnings.append(f"{t.name}.{f.name} looks like a foreign key but has no relationship")

    return errors, warnings


def _strip_fences(raw: str) -> str:
    """Some models wrap JSON in ```json ... ``` even when asked not to."""
    m = _FENCE.match(raw)
    return m.group(1) if m else raw


def _describe(err: dict, data) -> str:
    """A pydantic error as 'Template.subject: <problem>' rather than 'tables.2.fields.3'."""
    parts: list[str] = []
    node = data
    loc = list(err["loc"])
    i = 0
    while i < len(loc):
        key = loc[i]
        nxt = loc[i + 1] if i + 1 < len(loc) else None
        if key in ("tables", "fields", "relationships") and isinstance(nxt, int):
            item = _get(node, key, nxt)
            label = (item.get("name") or item.get("field")) if isinstance(item, dict) else None
            parts.append(str(label) if label else f"{key}[{nxt}]")
            node = item
            i += 2
            continue
        parts.append(str(key))
        node = _get(node, key)
        i += 1
    where = ".".join(parts) or "schema"
    msg = err["msg"].removeprefix("Value error, ")
    if err["type"] == "missing":
        msg = "required key is missing"
    elif err["type"] == "extra_forbidden":
        msg = "unknown key (not part of the schema)"
    return f"{where}: {msg}"


def _get(node, key, index=None):
    """node[key] (then [index]), or None if the path doesn't exist in the raw data."""
    try:
        value = node[key]
        return value[index] if index is not None else value
    except (KeyError, IndexError, TypeError):
        return None
