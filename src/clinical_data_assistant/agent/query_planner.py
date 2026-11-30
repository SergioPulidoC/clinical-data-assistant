"""Turn a question about a table into a validated query spec; code then computes the answer."""

import json
import re
from dataclasses import replace

from clinical_data_assistant.llm.base import LLMClient
from clinical_data_assistant.tools.query_spec import (
    QuerySpec,
    QuerySpecError,
    json_schema,
    parse_spec,
)
from clinical_data_assistant.tools.table_schema import TableSchema

SYSTEM_PROMPT_TEMPLATE = """You translate a question about the {name} table ({description}) \
into a query that code will run. You never compute answers yourself.

Columns (name, kind, allowed values; meaning):
{columns}

Query fields:
- conditions: first, copy word for word every condition the question puts on which patients \
count (each threshold, category or yes/no). Every one of them must then appear in filters. \
Ranges used to split the result into groups are not conditions; they go in group_by.
- filters: every condition on a value (a threshold, a category, a yes/no) goes here; all \
filters are combined with AND. Use only the allowed values. For several allowed values of one \
column, use the "in" operator.
- group_by: columns to split the result by. For a numeric column split into ranges, copy the \
ranges exactly as the question states them: each range's start (with start_excluded true when \
the start itself is not included, as in strictly above) and end. Leave out a start or end the \
question leaves open.
- metric: count (number of rows), share (fraction: of each group within the filtered rows, or \
of the filtered rows within the whole table when there is no grouping), or mean, median, min, \
max of the target columns. For the share of all patients that have some property, put the \
property in filters and use share with no grouping.
- targets: numeric columns to summarize, only for mean, median, min and max; count and share \
ignore targets.

Translate exactly what the question asks, nothing more."""

# Whether the user explicitly asked for a chart is a fact about their words, so code decides it.
CHART_REQUEST = re.compile(
    r"\b(chart|charts|plot|plots|plotted|graph|graphs|visual|visualize|visualise|visualization|"
    r"visualisation|histogram|diagram|bar ?chart|pie)\b",
    re.IGNORECASE,
)


# Comparison symbols the model misreads (it took "≥" for ">"), rewritten as plain ASCII.
_PLAIN_COMPARISONS = str.maketrans({"≥": ">=", "≤": "<=", "≠": "!="})


def plain_comparisons(question: str) -> str:
    """Rewrite ≥, ≤ and ≠ as >=, <= and != so the model reads them reliably."""
    return question.translate(_PLAIN_COMPARISONS)


def asks_for_chart(question: str) -> bool:
    """True if the question explicitly asks for a chart, plot, graph or other visual."""
    return CHART_REQUEST.search(question) is not None


def system_prompt(table: TableSchema) -> str:
    """The planner instructions, listing every column of the table."""
    lines = []
    for column in table.columns:
        values = f", values {' | '.join(map(str, column.values))}" if column.values else ""
        lines.append(f"- {column.name} ({column.kind}{values}): {column.description}")
    return SYSTEM_PROMPT_TEMPLATE.format(
        name=table.name, description=table.description, columns="\n".join(lines)
    )


class UnknownValueError(QuerySpecError):
    """Raised when a query uses a code the user never wrote (e.g. COPD class F doesn't exist)."""


def plan_query(client: LLMClient, question: str, table: TableSchema) -> QuerySpec:
    """Ask the model for a query spec constrained to this table's columns and values.

    Raises:
        UnknownValueError: If a filter uses a code (like a COPD class) the question doesn't
            contain: the schema forces a valid code even when the user asked for one that
            doesn't exist, so that code must be backed by the user's words.
        QuerySpecError: If the reply isn't a valid spec for the table.
    """
    response = client.chat(
        [
            {"role": "system", "content": system_prompt(table)},
            {"role": "user", "content": plain_comparisons(question)},
        ],
        response_schema=json_schema(table),
    )
    try:
        data = json.loads(response.content)
    except json.JSONDecodeError as exc:
        raise QuerySpecError(f"Planner reply is not JSON: {response.content[:200]!r}") from exc
    spec = parse_spec(data, table)
    check_literal_values(spec, table, question)
    return replace(spec, chart=asks_for_chart(question))


def check_literal_values(spec: QuerySpec, table: TableSchema, question: str) -> None:
    """Every code used in a filter on a literal column must appear in the question as a word.

    Raises:
        UnknownValueError: Naming the column's real values, so the user can pick one.
    """
    words = set(re.findall(r"[a-z0-9]+", question.lower()))
    for flt in spec.filters:
        column = table.column(flt.column)
        if not column.literal:
            continue
        values = flt.value if isinstance(flt.value, tuple) else (flt.value,)
        if any(str(value).lower() not in words for value in values):
            allowed = ", ".join(map(str, column.values))
            label = column.description.split(" (")[0]
            raise UnknownValueError(
                f"I couldn't match the {label} in your question to the data. "
                f"The values that exist are: {allowed}. Which one do you mean?"
            )
