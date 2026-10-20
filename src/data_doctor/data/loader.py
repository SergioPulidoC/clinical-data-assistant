"""Load the patient CSV into a validated, typed DataFrame."""

from collections.abc import Set as AbstractSet
from pathlib import Path

import pandas as pd

from data_doctor.config import PATIENT_CSV
from data_doctor.data.schema import (
    BINARY_COLUMNS,
    COLUMNS,
    FLOAT_COLUMNS,
    ID_COLUMN,
    INTEGER_COLUMNS,
    NOMINAL_CATEGORIES,
    ORDERED_CATEGORIES,
)


class PatientDataError(ValueError):
    """Raised when the patient CSV does not match the expected schema."""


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
    return _apply_types(raw)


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


def _apply_types(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    for col in INTEGER_COLUMNS + BINARY_COLUMNS:
        df[col] = _to_integer(df[col])
    for col in FLOAT_COLUMNS:
        df[col] = _to_numeric(df[col]).astype("float64")
    for col in BINARY_COLUMNS:
        _check_allowed(df[col], {0, 1})
    for col, categories in ORDERED_CATEGORIES.items():
        df[col] = _to_category(df[col], categories, ordered=True)
    for col, categories in NOMINAL_CATEGORIES.items():
        df[col] = _to_category(df[col], categories, ordered=False)
    return df


def _to_numeric(col: pd.Series) -> pd.Series:
    try:
        return pd.to_numeric(col)
    except ValueError as exc:
        raise PatientDataError(f"Non-numeric value in column '{col.name}': {exc}") from exc


def _to_integer(col: pd.Series) -> pd.Series:
    numbers = _to_numeric(col)
    if (numbers % 1 != 0).any():
        raise PatientDataError(f"Non-integer value in integer column '{col.name}'.")
    return numbers.astype("int64")


def _to_category(col: pd.Series, categories: tuple[str, ...], ordered: bool) -> pd.Series:
    _check_allowed(col, set(categories))
    return pd.Categorical(col, categories=list(categories), ordered=ordered)


def _check_allowed(col: pd.Series, allowed: AbstractSet[object]) -> None:
    unexpected = sorted(set(col.unique()) - allowed, key=str)
    if unexpected:
        raise PatientDataError(f"Unexpected values in column '{col.name}': {unexpected}.")
