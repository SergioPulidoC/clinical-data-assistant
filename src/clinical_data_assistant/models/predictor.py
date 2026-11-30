"""Predict ALT and COPD from partial patient descriptions, reporting every assumption made."""

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from clinical_data_assistant.data.coercion import coerce_to_schema
from clinical_data_assistant.data.schema import FEATURES
from clinical_data_assistant.models.bundle import ModelBundle, TrainedModel
from clinical_data_assistant.models.reference import FeatureValue


class UnknownFeatureError(ValueError):
    """Raised when an input names a feature that isn't in the schema."""


@dataclass(frozen=True)
class Prediction:
    """A prediction plus how each input was handled.

    Attributes:
        used_inputs: Given values the model used.
        assumed: Model features that weren't given, filled with the training default.
        ignored: Given values the model doesn't use (they can't change the prediction).
        out_of_range: Given numeric values outside the training range, with that range.
    """

    target: str
    value: float | None
    probabilities: dict[str, float] | None
    used_inputs: dict[str, FeatureValue]
    assumed: dict[str, FeatureValue]
    ignored: dict[str, FeatureValue]
    out_of_range: dict[str, tuple[float, float]]


class Predictor:
    """Serves the ALT and COPD models from a trained bundle."""

    def __init__(self, bundle: ModelBundle) -> None:
        self.bundle = bundle

    def predict_alt(self, inputs: Mapping[str, FeatureValue]) -> Prediction:
        """Predicted ALT value."""
        model = self.bundle.alt
        rows, prediction = self._prepare(model, inputs)
        value = float(model.estimator.predict(model.model_input(rows))[0])
        return Prediction(target=model.target, value=value, probabilities=None, **prediction)

    def predict_copd(self, inputs: Mapping[str, FeatureValue]) -> Prediction:
        """Probability of each COPD class."""
        model = self.bundle.copd
        rows, prediction = self._prepare(model, inputs)
        scores = model.estimator.predict_proba(model.model_input(rows))[0]
        probabilities = {
            str(cls): float(p) for cls, p in zip(model.estimator.classes_, scores, strict=True)
        }
        return Prediction(
            target=model.target, value=None, probabilities=probabilities, **prediction
        )

    def _prepare(
        self, model: TrainedModel, inputs: Mapping[str, FeatureValue]
    ) -> tuple[pd.DataFrame, dict]:
        unknown = sorted(set(inputs) - set(FEATURES))
        if unknown:
            raise UnknownFeatureError(f"Unknown features: {unknown}. Valid: {list(FEATURES)}.")

        defaults = self.bundle.reference.defaults
        # Every schema feature is filled so encoding works; only the model's features matter.
        complete = {col: inputs.get(col, defaults[col]) for col in FEATURES}
        rows = coerce_to_schema(pd.DataFrame([complete]))

        ranges = self.bundle.reference.numeric_ranges
        used = {col: inputs[col] for col in model.features if col in inputs}
        report = {
            "used_inputs": used,
            "assumed": {col: defaults[col] for col in model.features if col not in inputs},
            "ignored": {col: val for col, val in inputs.items() if col not in model.features},
            "out_of_range": {
                col: ranges[col]
                for col in used
                if col in ranges and not ranges[col][0] <= float(used[col]) <= ranges[col][1]
            },
        }
        return rows, report
