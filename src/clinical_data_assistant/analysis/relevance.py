"""Measure how much information each feature, or feature subset, carries about a target."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.model_selection import BaseCrossValidator, cross_validate

from clinical_data_assistant.config import SEED


@dataclass(frozen=True)
class ModelSpec:
    """An estimator and the feature columns it is trained on."""

    estimator: BaseEstimator
    columns: Sequence[str]


def mutual_information(
    X: pd.DataFrame,
    y: pd.Series,
    discrete_target: bool,
    seed: int = SEED,
) -> pd.Series:
    """Mutual information between each feature and the target, highest first."""
    scorer = mutual_info_classif if discrete_target else mutual_info_regression
    scores = scorer(X, y, random_state=seed)
    return pd.Series(scores, index=X.columns, name="mutual_information").sort_values(
        ascending=False
    )


def mutual_information_noise_floor(
    X: pd.DataFrame,
    y: pd.Series,
    discrete_target: bool,
    n_shuffles: int = 5,
    seed: int = SEED,
) -> float:
    """Highest mutual information any feature reaches against randomly shuffled targets.

    Scores at or below this level are indistinguishable from estimator noise.
    """
    rng = np.random.default_rng(seed)
    shuffled_maxima = [
        mutual_information(X, pd.Series(rng.permutation(y.to_numpy())), discrete_target, seed).max()
        for _ in range(n_shuffles)
    ]
    return float(max(shuffled_maxima))


def compare_models(
    specs: Mapping[str, ModelSpec],
    X: pd.DataFrame,
    y: pd.Series,
    cv: BaseCrossValidator,
    scoring: Sequence[str],
) -> pd.DataFrame:
    """Cross-validate each model on its feature subset; one row per model, mean score per metric."""
    rows = {}
    for name, spec in specs.items():
        scores = cross_validate(spec.estimator, X[list(spec.columns)], y, cv=cv, scoring=scoring)
        rows[name] = {metric: scores[f"test_{metric}"].mean() for metric in scoring}
    return pd.DataFrame.from_dict(rows, orient="index")
