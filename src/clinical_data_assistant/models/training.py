"""Train the ALT and COPD models on a training split and evaluate them on held-out data."""

import platform

import pandas as pd
import sklearn
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from clinical_data_assistant.config import SEED
from clinical_data_assistant.data.schema import ALT_TARGET, COPD_TARGET, FEATURES
from clinical_data_assistant.features import encode_features, source_feature
from clinical_data_assistant.models.bundle import ModelBundle, TrainedModel
from clinical_data_assistant.models.evaluation import evaluate_classification, evaluate_regression
from clinical_data_assistant.models.reference import fit_reference

TEST_SIZE: float = 0.2

# ALT: the EDA ablation showed BMI alone matches every richer model (R² ≈ 0.9996).
ALT_FEATURES: tuple[str, ...] = ("bmi",)
# COPD: no feature carries signal. Logistic regression gives calibrated class probabilities
# (close to the class frequencies) and is easy to explain; nothing more complex did better.
COPD_FEATURES: tuple[str, ...] = FEATURES


def split_patients(patients: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train/test split, stratified by COPD class so both sets keep the class balance."""
    return train_test_split(
        patients, test_size=TEST_SIZE, stratify=patients[COPD_TARGET], random_state=SEED
    )


def train_models(patients: pd.DataFrame) -> ModelBundle:
    """Fit both models on the training split and evaluate them on the held-out test split."""
    train, test = split_patients(patients)
    alt = _fit(ALT_TARGET, LinearRegression(), ALT_FEATURES, train)
    copd = _fit(
        COPD_TARGET,
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
        COPD_FEATURES,
        train,
    )
    return ModelBundle(
        alt=alt,
        copd=copd,
        reference=fit_reference(train),
        metrics={
            "alt": evaluate_regression(alt, train, test),
            "copd": evaluate_classification(copd, train, test),
            "n_train": len(train),
            "n_test": len(test),
        },
        metadata={
            "seed": str(SEED),
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
        },
    )


def _fit(
    target: str,
    estimator: BaseEstimator,
    features: tuple[str, ...],
    train: pd.DataFrame,
) -> TrainedModel:
    encoded = encode_features(train)
    columns = tuple(col for col in encoded.columns if source_feature(col) in features)
    y = train[target].astype(str) if target == COPD_TARGET else train[target]
    estimator.fit(encoded[list(columns)], y)
    return TrainedModel(
        target=target, estimator=estimator, features=features, encoded_columns=columns
    )
