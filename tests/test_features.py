import pandas as pd
import pytest

from data_doctor.config import PATIENT_CSV
from data_doctor.data.loader import load_patients
from data_doctor.features import encode_features


@pytest.fixture(scope="module")
def patients() -> pd.DataFrame:
    if not PATIENT_CSV.exists():
        pytest.skip("raw patient data not available")
    return load_patients()


def test_encoded_matrix_is_fully_numeric(patients):
    encoded = encode_features(patients)

    assert all(pd.api.types.is_numeric_dtype(dtype) for dtype in encoded.dtypes)
    assert not encoded.isna().any().any()
    assert len(encoded) == len(patients)


def test_ordered_categories_keep_their_order(patients):
    encoded = encode_features(patients)
    exercise = patients["exercise_frequency"].astype(str)

    assert set(encoded.loc[exercise == "None", "exercise_frequency"]) == {0}
    assert set(encoded.loc[exercise == "High", "exercise_frequency"]) == {3}


def test_diagnosis_is_one_hot_and_targets_are_excluded(patients):
    encoded = encode_features(patients)
    diagnosis_columns = [c for c in encoded.columns if c.startswith("diagnosis_code_")]

    assert len(diagnosis_columns) == 5
    assert (encoded[diagnosis_columns].sum(axis=1) == 1).all()
    assert "alanine_aminotransferase" not in encoded.columns
    assert "chronic_obstructive_pulmonary_disease" not in encoded.columns
