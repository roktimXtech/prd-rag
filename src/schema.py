"""Target output for schema generation: a database schema as validated data.

The LLM reads the PRD's Data Requirements and must produce a `Schema`.
These pydantic models are the single source of truth for that shape:

  Schema.model_json_schema()   -> JSON Schema handed to Ollama (`format=`), so
                                  generation is CONSTRAINED to this structure
  Schema.model_validate_json() -> parses and checks what comes back (Task 3)

Types are generic on purpose (uuid, string, timestamp, ...), not SQL. The LLM
only has to classify, which is easier to get right and to validate; turning
them into PostgreSQL/SQLite DDL later is a plain deterministic mapping.

What these models check on their own (structure of a single object):
  - only the known keys (extra="forbid": an invented key is an error)
  - types come from a fixed list; names are valid SQL identifiers
  - enum fields list their values; non-enum fields don't
Checks that span tables (does a relationship point at a real table? exactly
one primary key?) live in Task 3's validator, which reports all problems at once.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

FieldType = Literal[
    "uuid",       # UUID / GUID identifiers
    "string",     # short text: names, emails, phone numbers
    "text",       # long text: bodies, descriptions
    "integer",
    "decimal",    # money, measurements
    "boolean",
    "timestamp",  # date + time
    "date",
    "enum",       # one of a fixed set of values (see enum_values)
    "json",       # free-form structured data
]

# Letters, digits, underscores; not starting with a digit. Safe as a SQL
# identifier without quoting, and rules out "User Table" or "phone-number".
IDENTIFIER = r"^[A-Za-z_][A-Za-z0-9_]*$"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SchemaField(_Strict):
    name: str = Field(pattern=IDENTIFIER, description="Field name as written in the PRD, e.g. user_id")
    type: FieldType
    enum_values: list[str] = Field(default_factory=list, description="Allowed values; only for type 'enum'")
    nullable: bool = Field(default=False, description="True only if the PRD says the field can be empty")
    primary_key: bool = False
    description: str = ""

    @model_validator(mode="after")
    def _enum_values_match_type(self) -> "SchemaField":
        if self.type == "enum" and not self.enum_values:
            raise ValueError(f"enum field {self.name!r} needs enum_values")
        if self.type != "enum" and self.enum_values:
            raise ValueError(f"field {self.name!r} has enum_values but type {self.type!r}")
        return self


class Relationship(_Strict):
    """A foreign key: `field` in this table points at `references_table.references_field`.

    Read as many-to-one: many NotificationLog rows -> one User.
    """
    field: str = Field(pattern=IDENTIFIER, description="Foreign-key field in this table, e.g. user_id")
    references_table: str = Field(pattern=IDENTIFIER, description="Table it points to, e.g. User")
    references_field: str = Field(default="id", pattern=IDENTIFIER)


class Table(_Strict):
    name: str = Field(pattern=IDENTIFIER, description="Entity name as written in the PRD, e.g. NotificationLog")
    source_section: str = Field(description="PRD section it came from, e.g. '5.4 NotificationLog'")
    fields: list[SchemaField] = Field(min_length=1)
    relationships: list[Relationship] = Field(default_factory=list)


class Schema(_Strict):
    tables: list[Table] = Field(min_length=1)
    assumptions: list[str] = Field(
        default_factory=list,
        description="Anything inferred rather than stated in the PRD, e.g. 'fields are NOT NULL unless marked nullable'",
    )

    def table(self, name: str) -> Table | None:
        return next((t for t in self.tables if t.name == name), None)


def llm_json_schema() -> dict:
    """The JSON Schema we pass to Ollama's `format=` for constrained generation.

    Every key is made REQUIRED here, although the models give some defaults.
    Found the hard way: with nullable/primary_key/assumptions optional, the
    constrained model simply left them out (zero occurrences in the output),
    validation filled in False/[] - no primary keys, nothing nullable, no
    assumptions, and no error anywhere. Required keys force an explicit
    decision for each one. The models stay lenient for hand-written JSON.
    """
    schema = Schema.model_json_schema()
    for obj in [schema, *schema.get("$defs", {}).values()]:
        if "properties" in obj:
            obj["required"] = list(obj["properties"])
    return schema
