"""Held-out evaluation of each model against the baselines it has to beat."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)

from clinical_data_assistant.config import SEED
from clinical_data_assistant.models.bundle import TrainedModel

BASELINE_STRATEGIES: dict[str, str] = {
    "baseline_prior": "prior",
    "baseline_majority": "most_frequent",
    "baseline_stratified": "stratified",
}


def evaluate_regression(
    model: TrainedModel,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    """R², RMSE and MAE on the test set, for the model and a predict-the-mean baseline."""
    y_test = test[model.target]
    baseline = DummyRegressor().fit(_no_features(train), train[model.target])
    predictions = {
        "model": model.estimator.predict(model.model_input(test)),
        "baseline_mean": baseline.predict(_no_features(test)),
    }
    return {
        name: {
            "r2": float(r2_score(y_test, pred)),
            "rmse": float(root_mean_squared_error(y_test, pred)),
            "mae": float(mean_absolute_error(y_test, pred)),
        }
        for name, pred in predictions.items()
    }


def evaluate_classification(
    model: TrainedModel,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    """Log loss, macro-F1, accuracy and one-vs-rest AUC for the model and three baselines.

    Baselines: class frequencies as probabilities ("prior"), always the most common class
    ("majority"), and random guesses that follow the class frequencies ("stratified").
    """
    y_train, y_test = train[model.target].astype(str), test[model.target].astype(str)
    scored = {"model": (model.estimator, model.model_input(test))}
    for name, strategy in BASELINE_STRATEGIES.items():
        baseline = DummyClassifier(strategy=strategy, random_state=SEED)
        scored[name] = (baseline.fit(_no_features(train), y_train), _no_features(test))

    results = {}
    for name, (estimator, X) in scored.items():
        probabilities = estimator.predict_proba(X)
        predicted = estimator.predict(X)
        results[name] = {
            "log_loss": float(log_loss(y_test, probabilities, labels=estimator.classes_)),
            "macro_f1": float(f1_score(y_test, predicted, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y_test, predicted)),
            "auc_ovr": float(
                roc_auc_score(y_test, probabilities, multi_class="ovr", labels=estimator.classes_)
            ),
        }
    return results


def _no_features(df: pd.DataFrame) -> np.ndarray:
    """A placeholder feature matrix for baselines, which ignore their inputs."""
    return np.zeros((len(df), 1))
