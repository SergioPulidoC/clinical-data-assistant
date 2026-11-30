import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from clinical_data_assistant.analysis.relevance import (
    ModelSpec,
    compare_models,
    mutual_information,
    mutual_information_noise_floor,
)


@pytest.fixture
def synthetic() -> tuple[pd.DataFrame, pd.Series]:
    """A target driven by 'signal' only, plus a pure-noise feature."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"signal": rng.normal(size=500), "noise": rng.normal(size=500)})
    y = pd.Series(2 * X["signal"] + rng.normal(scale=0.1, size=500))
    return X, y


def test_informative_feature_clears_the_noise_floor(synthetic):
    X, y = synthetic

    scores = mutual_information(X, y, discrete_target=False)
    floor = mutual_information_noise_floor(X, y, discrete_target=False)

    assert scores.index[0] == "signal"
    assert scores["signal"] > floor
    assert scores["noise"] <= floor


def test_compare_models_scores_each_feature_subset(synthetic):
    X, y = synthetic
    specs = {
        "baseline": ModelSpec(DummyRegressor(), ["noise"]),
        "signal only": ModelSpec(LinearRegression(), ["signal"]),
        "noise only": ModelSpec(LinearRegression(), ["noise"]),
    }

    result = compare_models(specs, X, y, KFold(5, shuffle=True, random_state=0), ["r2"])

    assert list(result.index) == list(specs)
    assert result.loc["signal only", "r2"] > 0.99
    assert result.loc["noise only", "r2"] < 0.05
