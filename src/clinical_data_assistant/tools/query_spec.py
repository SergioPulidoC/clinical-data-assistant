"""The structured query the planner fills in: filters, grouping, a metric and its targets."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from clinical_data_assistant.llm.base import JsonSchema
from clinical_data_assistant.tools.table_schema import CategoryValue, Column, TableSchema

NUMERIC_OPS: tuple[str, ...] = ("==", "!=", ">", ">=", "<", "<=")
CATEGORICAL_OPS: tuple[str, ...] = ("==", "!=")
IN_OP: str = "in"
METRICS: tuple[str, ...] = ("count", "share", "mean", "median", "min", "max")
TARGET_METRICS: frozenset[str] = frozenset({"mean", "median", "min", "max"})

FilterValue = float | CategoryValue | tuple[CategoryValue, ...]


class QuerySpecError(ValueError):
    """Raised when a query spec doesn't fit the table it targets."""


@dataclass(frozen=True)
class Filter:
    """Keep rows where `column op value` holds; all filters are combined with AND."""

    column: str
    op: str
    value: FilterValue


@dataclass(frozen=True)
class Grouping:
    """Split results by a column; numeric columns can be cut at the given bin edges."""

    column: str
    bins: tuple[float, ...] = ()


@dataclass(frozen=True)
class QuerySpec:
    """What to compute: `metric` over the filtered rows, per group, for each target column."""

    metric: str
    filters: tuple[Filter, ...] = ()
    group_by: tuple[Grouping, ...] = ()
    targets: tuple[str, ...] = ()
    chart: bool = False


def json_schema(table: TableSchema) -> JsonSchema:
    """The schema the planner's reply must follow; every top-level field is required.

    `conditions` comes first: the model copies each condition from the question before writing
    the filters, so none gets dropped. `chart` is not in it: code decides that from the
    question's words (see query_planner).
    """
    numeric = [c.name for c in table.columns if c.kind == "numeric"]
    return {
        "type": "object",
        "properties": {
            "conditions": {"type": "array", "items": {"type": "string"}},
            "filters": {
                "type": "array",
                "items": {"anyOf": [s for c in table.columns for s in _filter_schemas(c)]},
            },
            "group_by": {
                "type": "array",
                "items": {"anyOf": [_grouping_schema(c) for c in table.columns]},
            },
            "metric": {"type": "string", "enum": list(METRICS)},
            "targets": {"type": "array", "items": {"type": "string", "enum": numeric}},
        },
        "required": ["conditions", "filters", "group_by", "metric", "targets"],
        "additionalProperties": False,
    }


def _filter_schemas(column: Column) -> list[dict[str, Any]]:
    def variant(ops: tuple[str, ...], value: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "column": {"type": "string", "enum": [column.name]},
                "op": {"type": "string", "enum": list(ops)},
                "value": value,
            },
            "required": ["column", "op", "value"],
        }

    if column.kind == "numeric":
        return [variant(NUMERIC_OPS, {"type": "number"})]
    allowed = {"enum": list(column.values)}
    return [
        variant(CATEGORICAL_OPS, allowed),
        variant((IN_OP,), {"type": "array", "items": allowed, "minItems": 1}),
    ]


RANGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "start": {"type": "number"},
        "start_excluded": {"type": "boolean"},
        "end": {"type": "number"},
    },
}


def _grouping_schema(column: Column) -> dict[str, Any]:
    """Numeric columns take ranges copied from the question; code turns them into cut points."""
    properties: dict[str, Any] = {"column": {"type": "string", "enum": [column.name]}}
    if column.kind == "numeric":
        properties["ranges"] = {"type": "array", "items": RANGE_SCHEMA}
    return {"type": "object", "properties": properties, "required": ["column"]}


def ranges_to_bins(ranges: list[Mapping[str, Any]], whole_number: bool) -> tuple[float, ...]:
    """Cut points from ranges as the user wrote them; only each range's start matters.

    An excluded start ("above 10") begins just after it: at 11 for whole numbers, at the next
    representable value otherwise. If every range has a start, the lowest one is the bottom of
    the data, not a cut ("0-4, 5-6, 7+" cuts at 5 and 7).
    """
    starts = []
    for rng in ranges:
        if rng.get("start") is None:
            continue
        start = float(rng["start"])
        if rng.get("start_excluded"):
            start = start + 1 if whole_number else math.nextafter(start, math.inf)
        starts.append(start)
    edges = sorted(set(starts))
    if edges and all(rng.get("start") is not None for rng in ranges):
        edges = edges[1:]
    return tuple(int(e) if e.is_integer() else e for e in edges)


def _grouping(data: Mapping[str, Any], table: TableSchema) -> Grouping:
    if "ranges" in data:
        column = _column(table, data["column"])
        return Grouping(column.name, ranges_to_bins(data["ranges"], column.whole_number))
    return Grouping(data["column"], tuple(sorted(data.get("bins") or ())))


def parse_spec(data: Mapping[str, Any], table: TableSchema) -> QuerySpec:
    """Build a QuerySpec from the planner's JSON (or a stored spec) and check it against the table.

    Groupings may give `ranges` (from the planner) or ready-made `bins` (stored specs).

    Raises:
        QuerySpecError: If a column, operator, value, metric or target doesn't fit.
    """
    try:
        spec = QuerySpec(
            metric=data["metric"],
            filters=tuple(
                Filter(f["column"], f["op"], _freeze(f["value"])) for f in data.get("filters", [])
            ),
            group_by=tuple(_grouping(g, table) for g in data.get("group_by", [])),
            targets=tuple(data.get("targets", [])),
            chart=bool(data.get("chart", False)),
        )
    except (KeyError, TypeError) as exc:
        raise QuerySpecError(f"Malformed query spec: {data!r}") from exc
    validate_spec(spec, table)
    return spec


def merge_follow_up(previous: QuerySpec, follow_up: QuerySpec) -> QuerySpec:
    """A follow-up about "those" patients: the previous filters plus the new ones.

    A new filter on a column the previous query already filtered replaces those conditions
    ("what about women?" after a question about men). Everything else (metric, grouping,
    targets, chart) comes from the follow-up, which says what to compute about them.
    """
    replaced = {flt.column for flt in follow_up.filters}
    kept = tuple(flt for flt in previous.filters if flt.column not in replaced)
    return replace(follow_up, filters=kept + follow_up.filters)


def repeat_follow_up(previous: QuerySpec, follow_up: QuerySpec) -> QuerySpec:
    """The previous query again, for other patients or as a chart ("same for males").

    Filters merge as in `merge_follow_up`; the computation (metric, targets, grouping, chart)
    stays the previous one, unless the follow-up groups differently or asks for a chart.
    """
    return replace(
        previous,
        filters=merge_follow_up(previous, follow_up).filters,
        group_by=follow_up.group_by or previous.group_by,
        chart=previous.chart or follow_up.chart,
    )


def validate_spec(spec: QuerySpec, table: TableSchema) -> None:
    """Check a spec against the table; the JSON schema already does most of this for the LLM.

    Raises:
        QuerySpecError: If anything in the spec doesn't fit the table.
    """
    if spec.metric not in METRICS:
        raise QuerySpecError(f"Unknown metric {spec.metric!r}")
    for flt in spec.filters:
        _check_filter(flt, _column(table, flt.column))
    for grouping in spec.group_by:
        column = _column(table, grouping.column)
        if grouping.bins and column.kind != "numeric":
            raise QuerySpecError(f"Only numeric columns can be binned, not {column.name!r}")
    if spec.metric in TARGET_METRICS and not spec.targets:
        raise QuerySpecError(f"Metric {spec.metric!r} needs at least one target column")
    for target in spec.targets:
        if _column(table, target).kind != "numeric":
            raise QuerySpecError(f"Target {target!r} is not numeric")


def _check_filter(flt: Filter, column: Column) -> None:
    if column.kind == "numeric":
        if flt.op not in NUMERIC_OPS or not isinstance(flt.value, int | float):
            raise QuerySpecError(f"Bad numeric filter: {flt}")
        return
    values = flt.value if flt.op == IN_OP else (flt.value,)
    if flt.op not in (*CATEGORICAL_OPS, IN_OP) or not isinstance(values, tuple):
        raise QuerySpecError(f"Bad categorical filter: {flt}")
    unknown = [v for v in values if v not in column.values]
    if unknown:
        raise QuerySpecError(f"Values {unknown} are not allowed for {column.name!r}")


def _column(table: TableSchema, name: str) -> Column:
    try:
        return table.column(name)
    except KeyError as exc:
        raise QuerySpecError(str(exc)) from exc


def _freeze(value: FilterValue | list[CategoryValue]) -> FilterValue:
    return tuple(value) if isinstance(value, list) else value
