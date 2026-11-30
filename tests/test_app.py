import pandas as pd

from clinical_data_assistant.agent.extraction import Extraction
from clinical_data_assistant.app.charts import probability_figure, query_figure
from clinical_data_assistant.app.details import prediction_inputs, rejected_inputs
from clinical_data_assistant.models.predictor import Prediction
from clinical_data_assistant.tools.query_engine import QueryResult
from clinical_data_assistant.tools.query_spec import Filter, Grouping, QuerySpec


def grouped(table: pd.DataFrame, *groups: str) -> QueryResult:
    spec = QuerySpec(metric="mean", group_by=tuple(Grouping(g) for g in groups), chart=True)
    return QueryResult(table, matched=10, total=10, description="", chart=True, spec=spec)


def prediction(probabilities: dict[str, float] | None = None, **fields: dict) -> Prediction:
    handled = {"used_inputs": {}, "assumed": {}, "ignored": {}, "out_of_range": {}} | fields
    value = None if probabilities else 30.0
    return Prediction("target", value, probabilities, **handled)


def test_a_grouped_result_draws_one_bar_per_group():
    table = pd.DataFrame({"readmitted": [0, 1], "count": [7000, 3000]})

    figure = query_figure(grouped(table, "readmitted"))

    assert list(figure.data[0].x) == ["0", "1"]  # flags shown as labels, not a numeric axis
    assert list(figure.data[0].y) == [7000, 3000]
    assert figure.layout.yaxis.title.text == "count"


def test_several_measures_get_their_own_panel_and_scale():
    table = pd.DataFrame({"readmitted": [0, 1], "glucose": [100.2, 100.6], "ratio": [0.5, 0.51]})

    figure = query_figure(grouped(table, "readmitted"))

    assert {a.text for a in figure.layout.annotations} == {"glucose", "ratio"}
    assert figure.layout.yaxis2.matches is None


def test_a_second_grouping_becomes_the_bar_color():
    table = pd.DataFrame({"sex": ["F", "F", "M", "M"], "smoker": ["No", "Yes"] * 2, "n": range(4)})

    figure = query_figure(grouped(table, "sex", "smoker"))

    assert [trace.name for trace in figure.data] == ["No", "Yes"]


def test_single_numbers_have_no_chart():
    result = QueryResult(pd.DataFrame({"count": [2961]}), 2961, 10000, "", chart=True)

    assert query_figure(result) is None


def test_class_probabilities_are_drawn_and_numeric_predictions_are_not():
    figure = probability_figure(prediction({"B": 0.3, "A": 0.7}))

    assert list(figure.data[0].y) == ["A", "B"]
    assert list(figure.data[0].x) == [0.7, 0.3]
    assert probability_figure(prediction()) is None


def test_inputs_say_how_each_value_was_handled():
    extraction = Extraction({"bmi": 45.0}, {"bmi": "BMI of 45"}, {"income": "not in the message"})
    result = prediction(
        used_inputs={"bmi": 45.0},
        assumed={"age": 50},
        ignored={"smoker": "Yes"},
        out_of_range={"bmi": (18.5, 40.0)},
    )

    rows = prediction_inputs(result, extraction).set_index("input")["how it was handled"]

    assert rows["bmi"] == 'from your message: "BMI of 45" (outside the training range 18.5 to 40)'
    assert rows["age"].startswith("not given")
    assert rows["smoker"].startswith("ignored")
    assert rejected_inputs(extraction) == ["income: not in the message"]


def ungrouped(metric: str, matched: int, filters: tuple = ()) -> QueryResult:
    spec = QuerySpec(metric=metric, filters=filters, targets=("bmi",) * (metric == "mean"))
    table = pd.DataFrame({metric: [matched]})
    return QueryResult(table, matched=matched, total=10000, description="", chart=True, spec=spec)


FEMALE_SMOKERS = (Filter("sex", "==", "Female"), Filter("smoker", "==", "Yes"))


def test_a_filtered_count_is_drawn_against_everyone_else():
    figure = query_figure(ungrouped("count", 1461, FEMALE_SMOKERS))

    assert list(figure.data[0].x) == ["Matching patients", "All other patients"]
    assert list(figure.data[0].y) == [1461, 8539]


def test_a_filtered_share_is_drawn_as_fractions_of_the_table():
    figure = query_figure(ungrouped("share", 1461, FEMALE_SMOKERS))

    assert list(figure.data[0].y) == [0.1461, 0.8539]


def test_a_single_mean_or_the_whole_table_has_nothing_to_compare():
    assert query_figure(ungrouped("mean", 2961, (Filter("smoker", "==", "Yes"),))) is None
    assert query_figure(ungrouped("count", 10000)) is None  # no filters: nobody to compare with
