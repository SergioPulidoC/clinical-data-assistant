"""Run a QuerySpec on a DataFrame with pandas, and describe what was computed in plain words."""

import math
import operator
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from clinical_data_assistant.tools.query_spec import (
    IN_OP,
    Filter,
    Grouping,
    QuerySpec,
    validate_spec,
)
from clinical_data_assistant.tools.table_schema import TableSchema

COMPARISONS: dict[str, Callable[[pd.Series, object], pd.Series]] = {
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
}
# Numeric columns with more distinct values than this are binned automatically when grouped.
MAX_GROUPS_WITHOUT_BINS: int = 15
AUTO_BINS: int = 5
DECIMALS: int = 3


@dataclass(frozen=True)
class QueryResult:
    """The computed table plus what the assistant needs to explain it.

    Attributes:
        table: One row per group (or a single row), one column per computed value.
        matched: Rows that passed the filters.
        total: Rows in the whole table.
        description: Plain-language account of the query, written by code.
        chart: Whether the user asked for a chart.
        spec: The query that produced it (follow-up questions build on its filters).
    """

    table: pd.DataFrame
    matched: int
    total: int
    description: str
    chart: bool
    spec: QuerySpec | None = None


def run_query(df: pd.DataFrame, spec: QuerySpec, table: TableSchema) -> QueryResult:
    """Filter, group and aggregate.

    Share is each group's fraction of the filtered rows, or, without grouping, the filtered
    rows' fraction of the whole table.

    Raises:
        QuerySpecError: If the spec doesn't fit the table.
    """
    validate_spec(spec, table)
    filtered = df[_mask(df, spec.filters)]
    if spec.group_by:
        result = _grouped(filtered, spec)
    else:
        result = pd.DataFrame([_ungrouped(filtered, spec, len(df))])
    return QueryResult(
        table=result.round(DECIMALS),
        matched=len(filtered),
        total=len(df),
        description=describe(spec, len(filtered), len(df)),
        chart=spec.chart,
        spec=spec,
    )


def _mask(df: pd.DataFrame, filters: tuple[Filter, ...]) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for flt in filters:
        column = df[flt.column]
        if flt.op == IN_OP:
            mask &= column.isin(flt.value)
        else:
            mask &= COMPARISONS[flt.op](column, flt.value)
    return mask


def _ungrouped(filtered: pd.DataFrame, spec: QuerySpec, total: int) -> dict[str, float]:
    if spec.metric == "count":
        return {"count": len(filtered)}
    if spec.metric == "share":
        return {"share": len(filtered) / total if total else math.nan}
    return {t: filtered[t].agg(spec.metric) for t in spec.targets}


def _grouped(filtered: pd.DataFrame, spec: QuerySpec) -> pd.DataFrame:
    keys = [_group_key(filtered, g) for g in spec.group_by]
    groups = filtered.groupby(keys, observed=False)
    if spec.metric == "count":
        result = groups.size().rename("count")
    elif spec.metric == "share":
        result = (groups.size() / len(filtered)).rename("share") if len(filtered) else groups.size()
    else:
        result = groups[list(spec.targets)].agg(spec.metric)
    return result.reset_index()


def _group_key(filtered: pd.DataFrame, grouping: Grouping) -> pd.Series:
    column = filtered[grouping.column]
    if grouping.bins:
        edges = [-math.inf, *grouping.bins, math.inf]
        return pd.cut(column, edges, right=False, labels=_bin_labels(grouping.bins))
    is_categorical = isinstance(column.dtype, pd.CategoricalDtype)
    too_many_values = column.nunique() > MAX_GROUPS_WITHOUT_BINS
    if not is_categorical and (pd.api.types.is_float_dtype(column) or too_many_values):
        return pd.cut(column, AUTO_BINS)
    return column


def _bin_labels(bins: tuple[float, ...]) -> list[str]:
    edges = [_number(b) for b in bins]
    middle = [f"{low} to <{high}" for low, high in zip(edges, edges[1:], strict=False)]
    return [f"<{edges[0]}", *middle, f">={edges[-1]}"]


def describe(spec: QuerySpec, matched: int, total: int) -> str:
    """A plain-language account of the query, so users can check what was computed."""
    parts = []
    if spec.filters:
        parts.append(f"Patients where {describe_filters(spec.filters)} ({matched:,} of {total:,})")
    else:
        parts.append(f"All {total:,} patients")
    if spec.group_by:
        groups = ", ".join(
            g.column + (f" (bins at {', '.join(map(_number, g.bins))})" if g.bins else "")
            for g in spec.group_by
        )
        parts.append(f"grouped by {groups}")
    targets = f" of {', '.join(spec.targets)}" if spec.targets else ""
    parts.append(f"{spec.metric}{targets}")
    return "; ".join(parts) + "."


def describe_filters(filters: tuple[Filter, ...]) -> str:
    """Filters in plain words, joined with "and"."""
    return " and ".join(_describe_filter(f) for f in filters)


def _describe_filter(flt: Filter) -> str:
    if flt.op == IN_OP and len(flt.value) == 1:
        return f"{flt.column} == {flt.value[0]}"
    if flt.op == IN_OP:
        return f"{flt.column} in ({', '.join(map(str, flt.value))})"
    return f"{flt.column} {flt.op} {_number(flt.value)}"


def _number(value: object) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)
