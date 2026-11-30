from pathlib import Path

import pandas as pd
import pytest

from clinical_data_assistant.config import PATIENT_CSV
from clinical_data_assistant.data.loader import PatientDataError, load_patients
from clinical_data_assistant.data.schema import ALT_TARGET, COLUMNS, COPD_TARGET

VALID_ROWS: list[dict[str, str]] = [
    {
        "patient_id": "P00000", "age": "69", "sex": "Male", "bmi": "25.3", "smoker": "No",
        "diagnosis_code": "D1", "medication_count": "1", "days_hospitalized": "9",
        "readmitted": "1", "last_lab_glucose": "100.8", "exercise_frequency": "None",
        "diet_quality": "Average", "income_bracket": "Middle", "education_level": "None",
        "urban": "0", "albumin_globulin_ratio": "0.8934",
        "chronic_obstructive_pulmonary_disease": "C", "alanine_aminotransferase": "25.4423",
    },
    {
        "patient_id": "P00001", "age": "32", "sex": "Female", "bmi": "27", "smoker": "Yes",
        "diagnosis_code": "D4", "medication_count": "0", "days_hospitalized": "0",
        "readmitted": "0", "last_lab_glucose": "106.3", "exercise_frequency": "High",
        "diet_quality": "Good", "income_bracket": "High", "education_level": "Tertiary",
        "urban": "1", "albumin_globulin_ratio": "0.7104",
        "chronic_obstructive_pulmonary_disease": "B", "alanine_aminotransferase": "27.0529",
    },
]  # fmt: skip


def write_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    csv_path = path / "patients.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def with_value(column: str, value: str) -> list[dict[str, str]]:
    return [{**VALID_ROWS[0], column: value}, VALID_ROWS[1]]


def test_none_is_kept_as_a_category_not_missing(tmp_path):
    df = load_patients(write_csv(tmp_path, VALID_ROWS))

    assert df.loc[0, "exercise_frequency"] == "None"
    assert df.loc[0, "education_level"] == "None"
    assert not df.isna().any().any()


def test_columns_get_schema_types(tmp_path):
    df = load_patients(write_csv(tmp_path, VALID_ROWS))

    assert df["age"].dtype == "int64"
    assert df["bmi"].dtype == "float64"
    assert df["exercise_frequency"].cat.ordered
    assert df["exercise_frequency"].cat.categories.tolist() == ["None", "Low", "Moderate", "High"]
    assert not df[COPD_TARGET].cat.ordered


def test_missing_column_is_rejected(tmp_path):
    rows = [{k: v for k, v in row.items() if k != "bmi"} for row in VALID_ROWS]

    with pytest.raises(PatientDataError, match="Missing: \\['bmi'\\]"):
        load_patients(write_csv(tmp_path, rows))


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("smoker", "", "Blank values"),
        ("exercise_frequency", "Daily", "Unexpected values"),
        (COPD_TARGET, "E", "Unexpected values"),
        ("readmitted", "2", "Unexpected values"),
        ("age", "forty", "Non-numeric"),
        ("medication_count", "1.5", "Non-integer"),
        (ALT_TARGET, "n/a", "Non-numeric"),
    ],
)
def test_invalid_values_are_rejected(tmp_path, column, value, message):
    with pytest.raises(PatientDataError, match=message):
        load_patients(write_csv(tmp_path, with_value(column, value)))


def test_duplicated_ids_are_rejected(tmp_path):
    rows = [VALID_ROWS[0], {**VALID_ROWS[1], "patient_id": "P00000"}]

    with pytest.raises(PatientDataError, match="Duplicated"):
        load_patients(write_csv(tmp_path, rows))


@pytest.mark.skipif(not PATIENT_CSV.exists(), reason="raw patient data not available")
def test_real_dataset_loads():
    df = load_patients()

    assert df.shape == (10_000, len(COLUMNS))
    assert (df["exercise_frequency"] == "None").sum() == 2012
