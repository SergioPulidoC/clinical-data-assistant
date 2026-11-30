import pytest

from clinical_data_assistant.data.schema import FEATURES
from clinical_data_assistant.evals.extraction import (
    CaseResult,
    count_matches,
    load_cases,
    summarize,
)


def result(expected: dict, predicted: dict, seconds: float = 1.0, error: str | None = None):
    return CaseResult("case", expected, predicted, {}, seconds, error)


def test_numbers_match_by_value():
    assert count_matches({"bmi": 22}, {"bmi": 22.0}) == (1, 0, 0)


def test_wrong_invented_and_missed_values_are_counted():
    expected = {"age": 55, "sex": "Male", "smoker": "Yes"}
    predicted = {"age": 55, "sex": "Female", "income_bracket": "High"}

    assert count_matches(expected, predicted) == (1, 2, 2)


def test_summary_aggregates_across_cases():
    summary = summarize(
        [
            result({"age": 55}, {"age": 55}, seconds=1.0),
            result({"age": 40, "sex": "Male"}, {"age": 40}, seconds=3.0),
            result({}, {}, seconds=2.0, error="bad json"),
        ]
    )

    assert summary["precision"] == 1.0
    assert summary["recall"] == pytest.approx(2 / 3)
    assert summary["exact_match"] == pytest.approx(1 / 3)
    assert summary["errors"] == 1
    assert summary["mean_seconds"] == 2.0


def test_shipped_cases_only_use_known_features():
    cases = load_cases()

    assert len({case.id for case in cases}) == len(cases)
    assert all(set(case.expected) <= set(FEATURES) for case in cases)
