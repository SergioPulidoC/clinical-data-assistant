import random

import pandas as pd
import pytest

from clinical_data_assistant.evals.query import (
    QueryCaseResult,
    answers_match,
    evaluate,
    results_match,
)
from clinical_data_assistant.evals.query_generation import (
    describe_request,
    sample_spec,
    spec_to_dict,
    validate_question,
)
from clinical_data_assistant.tools.query_engine import QueryResult
from clinical_data_assistant.tools.query_spec import (
    Filter,
    Grouping,
    QuerySpec,
    parse_spec,
    validate_spec,
)
from clinical_data_assistant.tools.table_schema import patient_table_schema

TABLE = patient_table_schema()


def result(table: pd.DataFrame) -> QueryResult:
    return QueryResult(table=table, matched=1, total=1, description="", chart=False)


def test_same_answer_in_a_different_row_order_matches():
    a = pd.DataFrame({"sex": ["Female", "Male"], "count": [3, 4]})
    b = pd.DataFrame({"count": [4, 3], "sex": ["Male", "Female"]})

    assert results_match(result(a), result(b)) == (True, "")


@pytest.mark.parametrize(
    ("other", "reason"),
    [
        (pd.DataFrame({"share": [0.4, 0.6], "sex": ["Female", "Male"]}), "columns differ"),
        (pd.DataFrame({"sex": ["Female"], "count": [3]}), "rows"),
        (pd.DataFrame({"sex": ["Female", "Male"], "count": [3, 5]}), "values differ"),
    ],
)
def test_different_answers_do_not_match(other, reason):
    expected = pd.DataFrame({"sex": ["Female", "Male"], "count": [3, 4]})

    matched, why = results_match(result(expected), result(other))

    assert not matched
    assert reason in why


def test_rounding_noise_is_tolerated():
    a = pd.DataFrame({"mean_bmi": [27.1234]})
    b = pd.DataFrame({"mean_bmi": [27.1236]})

    assert results_match(result(a), result(b))[0]


def case(correct: bool, source: str = "generated", stratum: str = "simple") -> QueryCaseResult:
    return QueryCaseResult("id", source, stratum, correct, "", "", "", 1.0)


def test_evaluation_applies_the_acceptance_criteria():
    results = [case(True, "brief", "brief")] + [case(True)] * 8 + [case(False)]

    summary = evaluate(results)

    assert summary["accuracy"] == pytest.approx(0.9)
    assert summary["brief"] == "1/1"
    assert summary["by_stratum"] == {"simple": "8/9"}
    assert summary["passes"] is True


def test_sampled_specs_are_valid_and_reproducible():
    specs = [sample_spec(random.Random(1), TABLE, c) for c in ("simple", "medium", "complex")]

    assert specs == [
        sample_spec(random.Random(1), TABLE, c) for c in ("simple", "medium", "complex")
    ]
    for spec in specs:
        validate_spec(spec, TABLE)
        assert parse_spec(spec_to_dict(spec), TABLE) == spec


def test_request_and_number_check_cover_thresholds_and_bins():
    spec = QuerySpec(
        "count",
        filters=(Filter("age", ">=", 52), Filter("smoker", "==", "Yes")),
        group_by=(Grouping("bmi", (25.0, 30.0)),),
    )

    assert describe_request(spec) == (
        "how many patients with age at least 52 and who smoke there are, "
        "broken down by BMI ranges split at 25 and 30"
    )
    assert validate_question("Smokers aged 52+, BMI under 25, 25-30, over 30?", spec) == []
    assert validate_question("Smokers over fifty, by BMI 25 and 30?", spec) == [
        "number 52 is missing"
    ]


@pytest.mark.parametrize(("expected_chart", "actual_chart"), [(True, False), (False, True)])
def test_a_missed_or_invented_chart_is_wrong(expected_chart, actual_chart):
    table = pd.DataFrame({"sex": ["Female", "Male"], "count": [3, 4]})
    expected = QueryResult(table=table, matched=7, total=7, description="", chart=expected_chart)
    actual = QueryResult(table=table, matched=7, total=7, description="", chart=actual_chart)

    matched, reason = answers_match(expected, actual)

    assert not matched
    assert "chart flag differs" in reason


def test_chart_specs_are_grouped_and_ask_for_a_chart():
    spec = sample_spec(random.Random(3), TABLE, "chart")

    assert spec.chart and spec.group_by
    assert describe_request(spec).endswith(", shown as a chart")


def test_empty_groups_without_a_mean_still_match():
    a = pd.DataFrame({"diagnosis_code": ["D1", "D2"], "bmi": [27.1, float("nan")]})
    b = pd.DataFrame({"diagnosis_code": ["D1", "D2"], "bmi": [27.1, float("nan")]})

    assert results_match(result(a), result(b)) == (True, "")


def test_a_missing_mean_where_one_was_expected_does_not_match():
    a = pd.DataFrame({"bmi": [27.1]})
    b = pd.DataFrame({"bmi": [float("nan")]})

    assert not results_match(result(a), result(b))[0]
