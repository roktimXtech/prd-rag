"""Score a generated schema against an expected (hand-written) one.

Validation (Task 3) asks "is this a usable schema?"; comparison asks "is it
the RIGHT schema?". A schema can pass every check and still call a field
`string` that should be `text`, or forget that subject is nullable.

Two kinds of metric, as in retrieval evaluation:
  recall     share of EXPECTED items that were found       (did we miss any?)
  precision  share of GENERATED items that were expected   (did we invent any?)
and, for fields found in both, per-attribute accuracy (type, enum values,
primary key, nullable). Descriptions and assumptions are free text, so they
aren't scored.

Tables match by exact name, fields by exact name within their table:
"user_id" vs "userId" is a real difference for a schema.
"""

from dataclasses import dataclass, field

from src.schema import Schema, SchemaField

ATTRIBUTES = ("type", "enum_values", "primary_key", "nullable")


@dataclass
class SchemaComparison:
    expected_tables: int = 0
    found_tables: int = 0
    generated_tables: int = 0
    expected_fields: int = 0
    found_fields: int = 0
    generated_fields: int = 0
    attribute_checks: dict[str, int] = field(default_factory=lambda: dict.fromkeys(ATTRIBUTES, 0))
    attribute_correct: dict[str, int] = field(default_factory=lambda: dict.fromkeys(ATTRIBUTES, 0))
    expected_relationships: int = 0
    found_relationships: int = 0
    generated_relationships: int = 0
    differences: list[str] = field(default_factory=list)

    # -- metrics -------------------------------------------------------------

    @staticmethod
    def _ratio(n: int, d: int) -> float:
        return n / d if d else 1.0  # nothing to find (or nothing generated) = nothing wrong

    @property
    def table_recall(self) -> float:
        return self._ratio(self.found_tables, self.expected_tables)

    @property
    def table_precision(self) -> float:
        return self._ratio(self.found_tables, self.generated_tables)

    @property
    def field_recall(self) -> float:
        return self._ratio(self.found_fields, self.expected_fields)

    @property
    def field_precision(self) -> float:
        return self._ratio(self.found_fields, self.generated_fields)

    def attribute_accuracy(self, attribute: str) -> float:
        return self._ratio(self.attribute_correct[attribute], self.attribute_checks[attribute])

    @property
    def relationship_recall(self) -> float:
        return self._ratio(self.found_relationships, self.expected_relationships)

    @property
    def relationship_precision(self) -> float:
        return self._ratio(self.found_relationships, self.generated_relationships)

    @property
    def exact(self) -> bool:
        """Everything scored matches (descriptions/assumptions aside)."""
        return not self.differences


def compare_schemas(expected: Schema, generated: Schema) -> SchemaComparison:
    c = SchemaComparison()
    exp_tables = {t.name: t for t in expected.tables}
    gen_tables = {t.name: t for t in generated.tables}
    c.expected_tables, c.generated_tables = len(exp_tables), len(gen_tables)
    c.expected_fields = sum(len(t.fields) for t in expected.tables)
    c.generated_fields = sum(len(t.fields) for t in generated.tables)

    for name, exp in exp_tables.items():
        gen = gen_tables.get(name)
        if gen is None:
            c.differences.append(f"missing table {name} ({len(exp.fields)} fields)")
            continue
        c.found_tables += 1
        gen_fields = {f.name: f for f in gen.fields}
        for ef in exp.fields:
            gf = gen_fields.get(ef.name)
            if gf is None:
                c.differences.append(f"missing field {name}.{ef.name}")
                continue
            c.found_fields += 1
            _compare_field(c, f"{name}.{ef.name}", ef, gf)
        exp_names = {f.name for f in exp.fields}
        for gf in gen.fields:
            if gf.name not in exp_names:
                c.differences.append(f"extra field {name}.{gf.name} (not in the expected schema)")

    for name in gen_tables.keys() - exp_tables.keys():
        c.differences.append(f"extra table {name} (not in the expected schema)")

    exp_rels = _relationships(expected)
    gen_rels = _relationships(generated)
    c.expected_relationships, c.generated_relationships = len(exp_rels), len(gen_rels)
    c.found_relationships = len(exp_rels & gen_rels)
    for t, f, rt, rf in sorted(exp_rels - gen_rels):
        c.differences.append(f"missing relationship {t}.{f} -> {rt}.{rf}")
    for t, f, rt, rf in sorted(gen_rels - exp_rels):
        c.differences.append(f"extra relationship {t}.{f} -> {rt}.{rf}")
    return c


def _compare_field(c: SchemaComparison, where: str, exp: SchemaField, gen: SchemaField) -> None:
    for attr in ATTRIBUTES:
        e, g = getattr(exp, attr), getattr(gen, attr)
        if attr == "enum_values" and exp.type != "enum" and gen.type != "enum":
            continue  # only meaningful where an enum is involved
        c.attribute_checks[attr] += 1
        if e == g:
            c.attribute_correct[attr] += 1
        else:
            c.differences.append(f"{where}: {attr} expected {e!r}, got {g!r}")


def _relationships(schema: Schema) -> set[tuple[str, str, str, str]]:
    return {(t.name, r.field, r.references_table, r.references_field)
            for t in schema.tables for r in t.relationships}


def comparison_report(c: SchemaComparison) -> str:
    lines = [
        f"tables         recall {c.table_recall:6.1%}  ({c.found_tables}/{c.expected_tables})"
        f"   precision {c.table_precision:6.1%}  ({c.found_tables}/{c.generated_tables})",
        f"fields         recall {c.field_recall:6.1%}  ({c.found_fields}/{c.expected_fields})"
        f"   precision {c.field_precision:6.1%}  ({c.found_fields}/{c.generated_fields})",
    ]
    for attr in ATTRIBUTES:
        lines.append(f"{attr:<14} accuracy {c.attribute_accuracy(attr):6.1%}"
                     f"  ({c.attribute_correct[attr]}/{c.attribute_checks[attr]})")
    lines.append(
        f"relationships  recall {c.relationship_recall:6.1%}  ({c.found_relationships}/{c.expected_relationships})"
        f"   precision {c.relationship_precision:6.1%}  ({c.found_relationships}/{c.generated_relationships})"
    )
    if c.differences:
        lines.append("\ndifferences:")
        lines += [f"  - {d}" for d in c.differences]
    else:
        lines.append("\nexact match (descriptions and assumptions not scored)")
    return "\n".join(lines)
