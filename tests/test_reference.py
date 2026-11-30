import pandas as pd

from clinical_data_assistant.data.coercion import coerce_to_schema
from clinical_data_assistant.data.schema import FEATURES
from clinical_data_assistant.models.reference import fit_reference

BASE = {
    "age": 40, "sex": "Male", "bmi": 25.0, "smoker": "No", "diagnosis_code": "D1",
    "medication_count": 2, "days_hospitalized": 3, "readmitted": 0, "last_lab_glucose": 100.0,
    "exercise_frequency": "None", "diet_quality": "Good", "income_bracket": "Low",
    "education_level": "Primary", "urban": 1, "albumin_globulin_ratio": 0.5,
}  # fmt: skip


def typed(rows: list[dict]) -> pd.DataFrame:
    return coerce_to_schema(pd.DataFrame(rows))


def test_defaults_are_medians_and_most_common_values():
    train = typed(
        [
            {**BASE, "age": 30, "bmi": 20.0, "smoker": "Yes", "readmitted": 1},
            {**BASE, "age": 41, "bmi": 30.0, "smoker": "Yes", "readmitted": 1},
            {**BASE, "age": 90, "bmi": 40.0, "smoker": "No", "readmitted": 0},
        ]
    )

    defaults = fit_reference(train).defaults

    assert set(defaults) == set(FEATURES)
    assert defaults["age"] == 41
    assert defaults["bmi"] == 30.0
    assert defaults["smoker"] == "Yes"
    assert defaults["readmitted"] == 1
    assert defaults["exercise_frequency"] == "None"


def test_integer_defaults_stay_integers():
    train = typed([{**BASE, "medication_count": 2}, {**BASE, "medication_count": 3}])

    assert isinstance(fit_reference(train).defaults["medication_count"], int)


def test_numeric_ranges_cover_only_numeric_features():
    train = typed([{**BASE, "bmi": 18.5}, {**BASE, "bmi": 35.0}])

    ranges = fit_reference(train).numeric_ranges

    assert ranges["bmi"] == (18.5, 35.0)
    assert "smoker" not in ranges
    assert "readmitted" not in ranges
