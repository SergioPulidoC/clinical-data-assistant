import pytest

from clinical_data_assistant.agent.evidence import check_evidence, numbers_in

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


def test_non_breaking_hyphens_match_plain_ones():
    question = "a low\u2011income patient"

    assert check_evidence(question, "income_bracket", "Low", "low-income") is None


@pytest.mark.parametrize("decade", ["in his 40s", "in his 40's"])
def test_decades_are_not_exact_ages(decade):
    question = f"A patient {decade} who smokes."

    assert "does not appear" in check_evidence(question, "age", 40, decade)


@pytest.mark.parametrize("evidence", ["no med", "none"])
def test_no_and_none_count_as_zero(evidence):
    question = "Pt takes no med. Prior meds: none."

    assert check_evidence(question, "medication_count", 0, evidence) is None
    assert "does not appear" in check_evidence(question, "medication_count", 2, evidence)


def test_numbers_next_to_units_still_count():
    question = "BMI 27.5, glucose 140mg, 3 meds"

    assert check_evidence(question, "last_lab_glucose", 140, "glucose 140mg") is None
    assert check_evidence(question, "medication_count", 3, "3 meds") is None


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("bmi of 21,3", [21.3]),  # decimal comma
        ("1,213 patients", [1213.0]),  # thousands comma
        ("1.213,5 and 1,213.5", [1213.5, 1213.5]),  # both marks: the last one is decimal
        ("BMI 27.5, age 52", [27.5, 52.0]),  # comma followed by a space separates numbers
        ("in his 40s", []),  # decades are never exact numbers
    ],
)
def test_numbers_are_read_in_either_decimal_convention(text, numbers):
    assert numbers_in(text) == numbers


def test_a_decimal_comma_supports_the_value():
    question = "predict ALT for a 18yo woman with a bmi of 21,3"

    assert check_evidence(question, "bmi", 21.3, "bmi of 21,3") is None
