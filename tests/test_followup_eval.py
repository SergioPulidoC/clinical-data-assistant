import random

import pytest

from clinical_data_assistant.agent.conversation import refers_back
from clinical_data_assistant.agent.query_planner import asks_for_chart
from clinical_data_assistant.evals.followup import FollowUpCaseResult, evaluate
from clinical_data_assistant.evals.followup_generation import (
    chart_case,
    generate_cases,
    prediction_case,
    repeat_case,
    those_filter_case,
)

WOMEN_SMOKERS_BY_DIET = {
    "question": "Share of female smokers by diet quality?",
    "expected": {
        "metric": "share",
        "filters": [
            {"column": "sex", "op": "==", "value": "Female"},
            {"column": "smoker", "op": "==", "value": "Yes"},
        ],
        "group_by": [{"column": "diet_quality", "bins": []}],
        "targets": [],
        "chart": False,
    },
}


@pytest.mark.parametrize("seed", range(5))
def test_repeat_changes_one_filter_and_keeps_the_computation(seed):
    message, expected = repeat_case(WOMEN_SMOKERS_BY_DIET, random.Random(seed))

    previous = WOMEN_SMOKERS_BY_DIET["expected"]
    assert {k: expected[k] for k in ("metric", "group_by", "chart")} == {
        k: previous[k] for k in ("metric", "group_by", "chart")
    }
    columns = [f["column"] for f in expected["filters"]]
    assert len(columns) == len(set(columns))  # a swapped column appears once
    assert "diet_quality" not in columns  # never a filter on the grouped column


@pytest.mark.parametrize("seed", range(5))
def test_those_filter_only_adds_conditions_on_new_columns(seed):
    message, expected = those_filter_case(WOMEN_SMOKERS_BY_DIET, random.Random(seed))

    assert expected["filters"][:2] == WOMEN_SMOKERS_BY_DIET["expected"]["filters"]
    assert expected["filters"][2]["column"] not in {"sex", "smoker", "diet_quality"}
    assert expected["metric"] == "count" and expected["group_by"] == []


def test_a_chart_follow_up_is_the_same_query_drawn():
    message, expected = chart_case(WOMEN_SMOKERS_BY_DIET, random.Random(0))

    assert expected == WOMEN_SMOKERS_BY_DIET["expected"] | {"chart": True}


def test_a_prediction_follow_up_changes_one_fact_and_uses_the_right_pronoun():
    first = {
        "question": "Predict ALT for a 40 year old woman",
        "expected": {"age": 40, "sex": "Female"},
    }

    message, expected = prediction_case(first, random.Random(1))

    changed = {f for f in expected if expected[f] != first["expected"].get(f)}
    assert len(changed) == 1
    assert "she" in message or "her" in message


def test_follow_ups_read_as_follow_ups_and_new_questions_as_new():
    for case in generate_cases():
        message = case["message"]
        is_follow_up = refers_back(message) or asks_for_chart(message)
        assert is_follow_up is (case["kind"] != "new_question"), case["id"]


def result(kind: str, correct: bool) -> FollowUpCaseResult:
    return FollowUpCaseResult("id", kind, "m", correct, "", "", "", 0.0)


def test_one_type_failing_twice_fails_even_with_high_accuracy():
    results = [result("repeat", True)] * 20 + [result("chart", False)] * 2

    summary = evaluate(results)

    assert summary["accuracy"] > 0.9
    assert summary["passes"] is False
