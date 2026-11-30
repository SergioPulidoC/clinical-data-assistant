"""Plotly charts for the app, drawn from what code computed (never from the LLM's text)."""

import plotly.express as px
import plotly.graph_objects as go

from clinical_data_assistant.analysis.plot_style import BLUE, GRAY, ORANGE, RED
from clinical_data_assistant.models.predictor import Prediction
from clinical_data_assistant.tools.query_engine import QueryResult

COLORS: list[str] = [BLUE, ORANGE, GRAY, RED]
MEASURE: str = "measure"


NO_CHART_NOTE: str = (
    "A single number has nothing to compare, so there's no chart. Ask for it split by a column "
    "(for example by sex or by age group) to get one."
)
PART_OF_WHOLE_METRICS: frozenset[str] = frozenset({"count", "share"})


def query_figure(result: QueryResult) -> go.Figure | None:
    """Bars per group, one panel per computed value; None if there's nothing to compare.

    An ungrouped count or share is drawn against the rest of the table (1,461 matching patients
    against the 8,539 others); a single mean, minimum or maximum gets no chart.
    """
    if result.spec is None or result.table.empty:
        return None
    if not result.spec.group_by:
        return part_of_whole_figure(result)
    groups = [g.column for g in result.spec.group_by]
    values = [c for c in result.table.columns if c not in groups]
    data = result.table.melt(id_vars=groups, value_vars=values, var_name=MEASURE)
    data[groups] = data[groups].astype(str)  # bins and 0/1 flags read as labels, in table order
    figure = px.bar(
        data,
        x=groups[0],
        y="value",
        color=groups[1] if len(groups) > 1 else None,
        facet_col=MEASURE if len(values) > 1 else None,
        barmode="group",
        color_discrete_sequence=COLORS,
    )
    figure.update_yaxes(matches=None, showticklabels=True)  # each measure keeps its own scale
    figure.for_each_annotation(lambda a: a.update(text=a.text.removeprefix(f"{MEASURE}=")))
    if len(values) == 1:
        figure.update_yaxes(title_text=values[0])
    return figure


def part_of_whole_figure(result: QueryResult) -> go.Figure | None:
    """The matching patients next to all the others; None if that comparison means nothing."""
    others = result.total - result.matched
    if result.spec is None or result.spec.metric not in PART_OF_WHOLE_METRICS or others <= 0:
        return None
    values = [result.matched, others]
    if result.spec.metric == "share":
        values = [v / result.total for v in values]
    figure = px.bar(
        x=["Matching patients", "All other patients"],
        y=values,
        labels={"x": "", "y": result.spec.metric},
        color_discrete_sequence=[BLUE],
    )
    if result.spec.metric == "share":
        figure.update_yaxes(range=[0, 1], tickformat=".0%")
    return figure


def probability_figure(prediction: Prediction) -> go.Figure | None:
    """Horizontal bars of each class's probability; None for a numeric prediction."""
    if prediction.probabilities is None:
        return None
    classes = sorted(prediction.probabilities)
    figure = px.bar(
        x=[prediction.probabilities[c] for c in classes],
        y=classes,
        orientation="h",
        labels={"x": "probability", "y": prediction.target},
        color_discrete_sequence=[BLUE],
    )
    figure.update_xaxes(range=[0, 1], tickformat=".0%")
    figure.update_yaxes(autorange="reversed")  # class A on top
    return figure
