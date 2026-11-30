"""Convert raw values (CSV strings or user inputs) to the schema's column types."""

from collections.abc import Set as AbstractSet

import pandas as pd

from clinical_data_assistant.data.schema import (
    BINARY_COLUMNS,
    FLOAT_COLUMNS,
    INTEGER_COLUMNS,
    NOMINAL_CATEGORIES,
    ORDERED_CATEGORIES,
)


class PatientDataError(ValueError):
    """Raised when patient data does not match the expected schema."""


def coerce_to_schema(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with every schema column that is present converted to its type.

    Raises:
        PatientDataError: If a value can't be converted or isn't an allowed value.
    """
    df = raw.copy()
    for col in _present(df, INTEGER_COLUMNS + BINARY_COLUMNS):
        df[col] = _to_integer(df[col])
    for col in _present(df, FLOAT_COLUMNS):
        df[col] = _to_numeric(df[col]).astype("float64")
    for col in _present(df, BINARY_COLUMNS):
        _check_allowed(df[col], {0, 1})
    for col, categories in ORDERED_CATEGORIES.items():
        if col in df:
            df[col] = _to_category(df[col], categories, ordered=True)
    for col, categories in NOMINAL_CATEGORIES.items():
        if col in df:
            df[col] = _to_category(df[col], categories, ordered=False)
    return df


def _present(df: pd.DataFrame, columns: tuple[str, ...]) -> list[str]:
    return [col for col in columns if col in df]


def _to_numeric(col: pd.Series) -> pd.Series:
    try:
        return pd.to_numeric(col)
    except (ValueError, TypeError) as exc:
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
