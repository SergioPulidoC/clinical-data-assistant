"""Turn the typed patient table into a numeric feature matrix for models."""

import pandas as pd

from clinical_data_assistant.data.schema import FEATURES, NOMINAL_CATEGORIES, ORDERED_CATEGORIES

ONE_HOT_COLUMNS: tuple[str, ...] = ("diagnosis_code",)


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode features as numbers: ordered and two-level categories as codes, the rest one-hot.

    Ordered categories become 0..k-1 from lowest to highest, two-level categories become 0/1
    in schema order (e.g. smoker No=0, Yes=1), and other nominal categories are one-hot encoded.
    """
    encoded = df[list(FEATURES)].copy()
    code_columns = list(ORDERED_CATEGORIES) + [
        col for col, levels in NOMINAL_CATEGORIES.items() if col in FEATURES and len(levels) == 2
    ]
    for col in code_columns:
        encoded[col] = encoded[col].cat.codes.astype("int64")
    return pd.get_dummies(encoded, columns=list(ONE_HOT_COLUMNS), dtype="int64")


def source_feature(encoded_column: str) -> str:
    """Name of the schema feature an encoded column came from (e.g. 'diagnosis_code_D3')."""
    for col in ONE_HOT_COLUMNS:
        if encoded_column.startswith(f"{col}_"):
            return col
    return encoded_column
