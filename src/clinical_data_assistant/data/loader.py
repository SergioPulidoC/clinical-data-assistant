"""Load the patient CSV into a validated, typed DataFrame."""

from pathlib import Path

import pandas as pd

from clinical_data_assistant.config import PATIENT_CSV
from clinical_data_assistant.data.coercion import PatientDataError, coerce_to_schema
from clinical_data_assistant.data.schema import COLUMNS, ID_COLUMN

__all__ = ["PatientDataError", "load_patients"]


def load_patients(path: Path = PATIENT_CSV) -> pd.DataFrame:
    """Read the patient CSV, validate it against the schema and apply column types.

    Raises:
        PatientDataError: If columns, values or IDs don't match the schema.
    """
    # keep_default_na=False stops pandas from turning the "None" category into NaN.
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    _check_columns(raw)
    _check_no_blanks(raw)
    _check_unique_ids(raw)
    return coerce_to_schema(raw)


def _check_columns(df: pd.DataFrame) -> None:
    if tuple(df.columns) != COLUMNS:
        missing = sorted(set(COLUMNS) - set(df.columns))
        extra = sorted(set(df.columns) - set(COLUMNS))
        raise PatientDataError(f"Unexpected columns or order. Missing: {missing}, extra: {extra}.")


def _check_no_blanks(df: pd.DataFrame) -> None:
    blanks = df.columns[(df.apply(lambda col: col.str.strip()) == "").any()].tolist()
    if blanks:
        raise PatientDataError(f"Blank values found in columns: {blanks}.")


def _check_unique_ids(df: pd.DataFrame) -> None:
    duplicated = df.loc[df[ID_COLUMN].duplicated(), ID_COLUMN].unique().tolist()
    if duplicated:
        raise PatientDataError(f"Duplicated {ID_COLUMN} values: {duplicated[:5]}.")
