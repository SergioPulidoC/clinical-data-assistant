import pytest

from clinical_data_assistant.config import PATIENT_CSV
from clinical_data_assistant.data.coercion import PatientDataError
from clinical_data_assistant.data.loader import load_patients
from clinical_data_assistant.models.bundle import ModelBundle
from clinical_data_assistant.models.predictor import Predictor, UnknownFeatureError
from clinical_data_assistant.models.store import LocalModelStore
from clinical_data_assistant.models.training import train_models

pytestmark = pytest.mark.skipif(not PATIENT_CSV.exists(), reason="raw patient data not available")


@pytest.fixture(scope="module")
def bundle() -> ModelBundle:
    return train_models(load_patients())


@pytest.fixture(scope="module")
def predictor(bundle) -> Predictor:
    return Predictor(bundle)


def test_alt_model_matches_the_eda_finding(bundle):
    alt = bundle.metrics["alt"]

    assert bundle.alt.encoded_columns == ("bmi",)
    assert alt["model"]["r2"] > 0.999
    assert alt["baseline_mean"]["r2"] < 0.01


def test_copd_model_is_evaluated_against_every_baseline(bundle):
    copd = bundle.metrics["copd"]

    assert set(copd) == {"model", "baseline_prior", "baseline_majority", "baseline_stratified"}
    # No signal: the model's log loss stays within a whisker of the class-frequency baseline.
    assert copd["model"]["log_loss"] == pytest.approx(copd["baseline_prior"]["log_loss"], abs=0.02)


def test_training_is_reproducible(bundle):
    assert train_models(load_patients()).metrics == bundle.metrics


def test_alt_reports_assumed_and_ignored_inputs(predictor, bundle):
    prediction = predictor.predict_alt({"age": 44, "sex": "Female", "urban": 1})

    assert prediction.assumed == {"bmi": bundle.reference.defaults["bmi"]}
    assert prediction.ignored == {"age": 44, "sex": "Female", "urban": 1}
    assert prediction.used_inputs == {}
    assert prediction.value == pytest.approx(bundle.reference.defaults["bmi"], abs=0.2)


def test_alt_uses_bmi_when_given(predictor):
    prediction = predictor.predict_alt({"bmi": 31.0})

    assert prediction.value == pytest.approx(31.0, abs=0.1)
    assert prediction.assumed == {}
    assert prediction.out_of_range == {}


def test_values_outside_the_training_range_are_flagged(predictor):
    prediction = predictor.predict_alt({"bmi": 50.0})

    assert "bmi" in prediction.out_of_range


def test_copd_returns_probabilities_for_every_class(predictor):
    prediction = predictor.predict_copd({"age": 55, "sex": "Male", "smoker": "Yes"})

    assert set(prediction.probabilities) == {"A", "B", "C", "D"}
    assert sum(prediction.probabilities.values()) == pytest.approx(1.0)
    assert prediction.value is None
    assert "bmi" in prediction.assumed
    assert prediction.ignored == {}


def test_unknown_features_are_rejected(predictor):
    with pytest.raises(UnknownFeatureError, match="cholesterol"):
        predictor.predict_alt({"cholesterol": 200})


def test_invalid_values_are_rejected(predictor):
    with pytest.raises(PatientDataError):
        predictor.predict_copd({"exercise_frequency": "Daily"})


def test_bundle_survives_a_save_and_load(bundle, tmp_path):
    store = LocalModelStore(tmp_path / "models.pkl")
    store.save(bundle)

    loaded = store.load()

    assert loaded.metrics == bundle.metrics
    assert Predictor(loaded).predict_alt({"bmi": 25.0}).value == pytest.approx(25.0, abs=0.1)


def test_loading_before_training_explains_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="clinical_data_assistant.models.train"):
        LocalModelStore(tmp_path / "missing.pkl").load()
