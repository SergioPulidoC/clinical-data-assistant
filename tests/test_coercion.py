import pandas as pd
import pytest

from clinical_data_assistant.data.coercion import PatientDataError, coerce_to_schema


def test_only_present_columns_are_converted():
    typed = coerce_to_schema(pd.DataFrame([{"bmi": "27.5", "smoker": "Yes", "readmitted": 1}]))

    assert list(typed.columns) == ["bmi", "smoker", "readmitted"]
    assert typed["bmi"].dtype == "float64"
    assert typed["smoker"].cat.categories.tolist() == ["No", "Yes"]
    assert typed["readmitted"].dtype == "int64"


def test_user_style_inputs_are_accepted():
    typed = coerce_to_schema(pd.DataFrame([{"age": 55, "readmitted": True, "bmi": 30}]))

    assert typed.loc[0, "age"] == 55
    assert typed.loc[0, "readmitted"] == 1
    assert typed.loc[0, "bmi"] == 30.0


@pytest.mark.parametrize(
    ("column", "value"),
    [("exercise_frequency", "Daily"), ("age", "forty"), ("age", None), ("urban", 2)],
)
def test_invalid_inputs_are_rejected(column, value):
    with pytest.raises(PatientDataError):
        coerce_to_schema(pd.DataFrame([{column: value}]))
