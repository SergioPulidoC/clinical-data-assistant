"""Containers for trained models and everything needed to serve them."""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator

from clinical_data_assistant.features import encode_features
from clinical_data_assistant.models.reference import TrainingReference


@dataclass(frozen=True)
class TrainedModel:
    """A fitted estimator plus the schema features and encoded columns it was trained on."""

    target: str
    estimator: BaseEstimator
    features: tuple[str, ...]
    encoded_columns: tuple[str, ...]

    def model_input(self, typed_rows: pd.DataFrame) -> pd.DataFrame:
        """Encode typed rows (with every schema feature) into this model's input columns."""
        return encode_features(typed_rows)[list(self.encoded_columns)]


@dataclass(frozen=True)
class ModelBundle:
    """Both models, the training reference and the held-out evaluation, saved together."""

    alt: TrainedModel
    copd: TrainedModel
    reference: TrainingReference
    metrics: dict[str, Any]
    metadata: dict[str, str] = field(default_factory=dict)
