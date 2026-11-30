"""Statistics from the training data used at prediction time: defaults and valid ranges."""

from dataclasses import dataclass

import pandas as pd

from clinical_data_assistant.data.schema import (
    BINARY_COLUMNS,
    FEATURES,
    FLOAT_COLUMNS,
    INTEGER_COLUMNS,
)

FeatureValue = int | float | str


@dataclass(frozen=True)
class TrainingReference:
    """Typical value per feature (to fill missing inputs) and numeric ranges seen in training."""

    defaults: dict[str, FeatureValue]
    numeric_ranges: dict[str, tuple[float, float]]


def fit_reference(train: pd.DataFrame) -> TrainingReference:
    """Medians for numeric features, most common value for categorical and binary ones."""
    defaults: dict[str, FeatureValue] = {}
    for col in FEATURES:
        if col in INTEGER_COLUMNS:
            defaults[col] = int(round(train[col].median()))
        elif col in FLOAT_COLUMNS:
            defaults[col] = round(float(train[col].median()), 2)
        elif col in BINARY_COLUMNS:
            defaults[col] = int(train[col].mode().iloc[0])
        else:
            defaults[col] = str(train[col].mode().iloc[0])
    numeric_ranges = {
        col: (float(train[col].min()), float(train[col].max()))
        for col in FEATURES
        if col in INTEGER_COLUMNS + FLOAT_COLUMNS
    }
    return TrainingReference(defaults=defaults, numeric_ranges=numeric_ranges)
