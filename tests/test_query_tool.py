import json
from collections.abc import Sequence

import pandas as pd
import pytest

from clinical_data_assistant.agent.query_planner import (
    UnknownValueError,
    asks_for_chart,
    check_literal_values,
    plain_comparisons,
    plan_query,
    system_prompt,
)
from clinical_data_assistant.data.coercion import coerce_to_schema
from clinical_data_assistant.llm.base import ChatResponse, JsonSchema, LLMClient, Message
from clinical_data_assistant.tools.query_engine import run_query
from clinical_data_assistant.tools.query_spec import (
    Filter,
    Grouping,
    QuerySpec,
    QuerySpecError,
    json_schema,
    parse_spec,
    ranges_to_bins,
)
from clinical_data_assistant.tools.table_schema import patient_table_schema

TABLE = patient_table_schema()


@pytest.fixture
def patients() -> pd.DataFrame:
    rows = [
        {"age": 30, "sex": "Male", "smoker": "Yes", "readmitted": 1, "last_lab_glucose": 70.0},
        {"age": 45, "sex": "Male", "smoker": "No", "readmitted": 1, "last_lab_glucose": 100.0},
        {"age": 50, "sex": "Female", "smoker": "Yes", "readmitted": 0, "last_lab_glucose": 130.0},
        {"age": 65, "sex": "Male", "smoker": "Yes", "readmitted": 1, "last_lab_glucose": 190.0},
    ]
    return coerce_to_schema(pd.DataFrame(rows))


def spec_dict(**overrides) -> dict:
    return {"filters": [], "group_by": [], "metric": "count", "targets": [], "chart": False} | (
        overrides
    )


# --- spec validation -------------------------------------------------------------------------


def test_schema_constrains_filters_to_each_columns_values():
    variants = json_schema(TABLE)["properties"]["filters"]["items"]["anyOf"]
    smoker = [v for v in variants if v["properties"]["column"]["enum"] == ["smoker"]]

    assert {"enum": ["No", "Yes"]} in [v["properties"]["value"] for v in smoker]
    assert json_schema(TABLE)["required"] == [
        "conditions",
        "filters",
        "group_by",
        "metric",
        "targets",
    ]


def test_valid_spec_is_parsed():
    spec = parse_spec(
        spec_dict(
            filters=[{"column": "sex", "op": "in", "value": ["Male"]}],
            group_by=[{"column": "age", "bins": [60, 40]}],
        ),
        TABLE,
    )

    assert spec.filters == (Filter("sex", "in", ("Male",)),)
    assert spec.group_by == (Grouping("age", (40, 60)),)  # bin edges are sorted


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"filters": [{"column": "cholesterol", "op": ">", "value": 1}]}, "No column"),
        ({"filters": [{"column": "smoker", "op": "==", "value": "Sometimes"}]}, "not allowed"),
        ({"filters": [{"column": "smoker", "op": ">", "value": "Yes"}]}, "Bad categorical"),
        ({"filters": [{"column": "age", "op": "==", "value": "old"}]}, "Bad numeric"),
        ({"metric": "mean"}, "needs at least one target"),
        ({"metric": "mean", "targets": ["sex"]}, "not numeric"),
        ({"group_by": [{"column": "sex", "bins": [1]}]}, "Only numeric"),
        ({"metric": "sum"}, "Unknown metric"),
    ],
)
def test_invalid_specs_are_rejected(overrides, message):
    with pytest.raises(QuerySpecError, match=message):
        parse_spec(spec_dict(**overrides), TABLE)


# --- engine ----------------------------------------------------------------------------------


def run(patients: pd.DataFrame, **spec_fields) -> pd.DataFrame:
    return run_query(patients, QuerySpec(**spec_fields), TABLE).table


def test_filters_are_combined_with_and(patients):
    filters = (Filter("sex", "==", "Male"), Filter("age", ">", 40), Filter("readmitted", "==", 1))

    assert run(patients, metric="count", filters=filters)["count"].item() == 2


def test_share_without_grouping_is_relative_to_the_whole_table(patients):
    table = run(patients, metric="share", filters=(Filter("smoker", "==", "Yes"),))

    assert table["share"].item() == 0.75


def test_share_with_grouping_is_relative_to_the_filtered_rows(patients):
    table = run(
        patients,
        metric="share",
        filters=(Filter("smoker", "==", "Yes"),),
        group_by=(Grouping("readmitted"),),
    )

    assert dict(zip(table["readmitted"], table["share"], strict=True)) == {0: 0.333, 1: 0.667}


def test_numeric_bins_get_readable_labels(patients):
    table = run(patients, metric="count", group_by=(Grouping("last_lab_glucose", (80, 120)),))

    assert table["last_lab_glucose"].tolist() == ["<80", "80 to <120", ">=120"]
    assert table["count"].tolist() == [1, 1, 2]


def test_means_are_computed_per_group_for_each_target(patients):
    table = run(
        patients, metric="mean", targets=("age", "last_lab_glucose"), group_by=(Grouping("sex"),)
    )

    male = table[table["sex"] == "Male"]
    assert male["age"].item() == pytest.approx(46.667)
    assert male["last_lab_glucose"].item() == pytest.approx(120.0)


def test_description_says_what_was_computed(patients):
    result = run_query(
        patients,
        QuerySpec(metric="count", filters=(Filter("sex", "in", ("Male",)), Filter("age", ">", 40))),
        TABLE,
    )

    assert result.description == "Patients where sex == Male and age > 40 (2 of 4); count."
    assert (result.matched, result.total) == (2, 4)


# --- planner ---------------------------------------------------------------------------------


class FakeLLM(LLMClient):
    def __init__(self, content: str) -> None:
        self.content = content

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[JsonSchema] | None = None,
        response_schema: JsonSchema | None = None,
    ) -> ChatResponse:
        assert response_schema == json_schema(TABLE)
        return ChatResponse(content=self.content)


def test_planner_returns_a_validated_spec():
    reply = spec_dict(filters=[{"column": "smoker", "op": "==", "value": "Yes"}])

    spec = plan_query(FakeLLM(json.dumps(reply)), "How many smokers?", TABLE)

    assert spec == QuerySpec(metric="count", filters=(Filter("smoker", "==", "Yes"),))


def test_planner_rejects_non_json():
    with pytest.raises(QuerySpecError):
        plan_query(FakeLLM("about 3000"), "How many smokers?", TABLE)


def test_planner_prompt_lists_columns_with_values():
    prompt = system_prompt(TABLE)

    assert "- smoker (categorical, values No | Yes)" in prompt
    assert "- alanine_aminotransferase (numeric)" in prompt


@pytest.mark.parametrize(
    ("question", "wanted"),
    [
        ("Show a chart of smokers by sex", True),
        ("Plot BMI by diet quality", True),
        ("pct of pts by edu level, as graph?", True),
        ("Average ALT broken down by sex", False),
        ("How do smokers split by readmission?", False),
        ("Any chartreuse-colored reports?", False),  # whole words only
    ],
)
def test_only_explicit_requests_get_a_chart(question, wanted):
    assert asks_for_chart(question) is wanted


def test_code_decides_the_chart_flag_whatever_the_model_says():
    reply = spec_dict(chart=True)  # the model claims a chart; the question doesn't ask for one

    spec = plan_query(FakeLLM(json.dumps(reply)), "How many patients by sex?", TABLE)

    assert spec.chart is False


@pytest.mark.parametrize(
    ("ranges", "whole_number", "bins"),
    [
        # "0-4, 5-6, 7+" on a whole-number column: the 0 is the bottom of the data, not a cut
        ([{"start": 0, "end": 4}, {"start": 5, "end": 6}, {"start": 7}], True, (5, 7)),
        # "<34, 34-38, 39+": the first range is open below, so every start is a cut
        ([{"end": 34}, {"start": 34, "end": 38}, {"start": 39}], True, (34, 39)),
        # "10 days or fewer, more than 10": strictly above 10 starts at 11 for whole numbers
        ([{"end": 10}, {"start": 10, "start_excluded": True}], True, (11,)),
        # "<25.6, 25.6-29.4, >29.4" on a decimal column
        ([{"end": 25.6}, {"start": 25.6, "end": 29.4}, {"start": 29.4}], False, (25.6, 29.4)),
    ],
)
def test_ranges_become_cut_points(ranges, whole_number, bins):
    assert ranges_to_bins(ranges, whole_number) == bins


def test_strictly_above_on_a_decimal_column_excludes_the_value_itself():
    (edge,) = ranges_to_bins([{"end": 29.4}, {"start": 29.4, "start_excluded": True}], False)

    assert 29.4 < edge < 29.4000001


def test_planner_ranges_are_converted_using_the_column_type():
    spec = parse_spec(
        spec_dict(group_by=[{"column": "age", "ranges": [{"start": 0, "end": 38}, {"start": 39}]}]),
        TABLE,
    )

    assert spec.group_by == (Grouping("age", (39,)),)


def test_comparison_symbols_are_rewritten_as_ascii():
    assert plain_comparisons("BMI≥30.5 & age≤38, sex≠Male") == "BMI>=30.5 & age<=38, sex!=Male"


@pytest.mark.parametrize(
    ("question", "column", "value"),
    [
        ("How many CODP F patients are there?", "chronic_obstructive_pulmonary_disease", "D"),
        ("Patients with diagnosis D7?", "diagnosis_code", "D5"),
    ],
)
def test_a_code_the_user_never_wrote_is_refused(question, column, value):
    spec = QuerySpec("count", filters=(Filter(column, "==", value),))

    with pytest.raises(UnknownValueError, match="The values that exist are"):
        check_literal_values(spec, TABLE, question)


@pytest.mark.parametrize(
    ("question", "flt"),
    [
        (
            "How many COPD class d patients?",
            Filter("chronic_obstructive_pulmonary_disease", "==", "D"),
        ),
        (
            "COPD C/D pts in the city?",
            Filter("chronic_obstructive_pulmonary_disease", "in", ("C", "D")),
        ),
        ("Dx D3, how many?", Filter("diagnosis_code", "==", "D3")),
        ("How many smokers?", Filter("smoker", "==", "Yes")),  # not a literal column
    ],
)
def test_codes_the_user_wrote_are_accepted(question, flt):
    check_literal_values(QuerySpec("count", filters=(flt,)), TABLE, question)
