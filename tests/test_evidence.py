import pytest

from data_doctor.agent.evidence import check_evidence

QUESTION = (
    "Predict ALT for a seventy-two year old woman, BMI of 27.5, who doesn’t exercise "
    "and takes five medications."
)


@pytest.mark.parametrize(
    ("feature", "value", "evidence"),
    [
        ("sex", "Female", "woman"),
        ("bmi", 27.5, "BMI of 27.5"),
        ("age", 72, "seventy-two year old"),
        ("medication_count", 5, "five medications"),
        ("exercise_frequency", "None", "doesn't exercise"),  # straight vs curly apostrophe
        ("sex", "Female", "  Woman. "),  # case and surrounding punctuation are ignored
    ],
)
def test_supported_values_pass(feature, value, evidence):
    assert check_evidence(QUESTION, feature, value, evidence) is None


@pytest.mark.parametrize(
    ("feature", "value", "evidence", "reason"),
    [
        ("smoker", "Yes", "smokes daily", "not in the question"),
        ("income_bracket", "High", "", "no evidence"),
        ("bmi", 30.0, "BMI of 27.5", "does not appear"),
        ("age", 70, "seventy-two year old", "does not appear"),
    ],
)
def test_unsupported_values_are_rejected(feature, value, evidence, reason):
    assert reason in check_evidence(QUESTION, feature, value, evidence)


def test_binary_features_do_not_need_digits():
    question = "a man who wasn't readmitted"

    assert check_evidence(question, "readmitted", 0, "wasn't readmitted") is None
