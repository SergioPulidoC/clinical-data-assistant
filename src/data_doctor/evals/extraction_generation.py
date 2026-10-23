"""Build candidate extraction cases label-first, for human review.

Usage: python -m data_doctor.evals.extraction_generation
Then review evals/review/extraction_candidates.json and run python -m data_doctor.evals.review.
"""

import json
import random
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from data_doctor.agent.evidence import NUMERIC_FEATURES
from data_doctor.agent.extraction import FEATURE_GUIDE
from data_doctor.config import EVALS_DIR, SEED
from data_doctor.data.schema import (
    BINARY_COLUMNS,
    FEATURES,
    FLOAT_COLUMNS,
    NOMINAL_CATEGORIES,
    ORDERED_CATEGORIES,
)
from data_doctor.evals.generation import generate_question, held_out_violations
from data_doctor.models.reference import FeatureValue

CANDIDATES_PATH: Path = EVALS_DIR / "review" / "extraction_candidates.json"

# Plain words any clinician uses; every other quoted example in the prompt's guide is held out.
BASIC_WORDS: frozenset[str] = frozenset(
    {"man", "male", "he", "woman", "female", "she", "smoker", "smokes", "city"}
    | {"primary", "secondary", "tertiary"}
)
# Quoted examples in the guide; an apostrophe followed by a letter ("doesn't") is part of a word.
QUOTED_PHRASE = re.compile(r"'((?:[^']|'(?=[a-z]))+)'")
HELD_OUT_PHRASES: tuple[str, ...] = tuple(
    sorted(
        {
            phrase
            for guide in FEATURE_GUIDE.values()
            for phrase in QUOTED_PHRASE.findall(guide)
            if phrase not in BASIC_WORDS
        }
    )
)

# Ranges for sampled numbers (inside the training data's ranges).
NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "age": (18, 89),
    "bmi": (16.0, 40.0),
    "medication_count": (0, 10),
    "days_hospitalized": (1, 15),
    "last_lab_glucose": (70, 180),
    "albumin_globulin_ratio": (0.1, 1.0),
}
DECIMALS: dict[str, int] = {"bmi": 1, "albumin_globulin_ratio": 2}

# What each fact means, for the generator. Worded to avoid the prompt's examples.
FACT_TEXT: dict[str, dict[FeatureValue, str] | str] = {
    "age": "is {} years old",
    "sex": {"Male": "is a man", "Female": "is a woman"},
    "bmi": "has a BMI of {}",
    "smoker": {"Yes": "currently smokes", "No": "does not smoke"},
    "diagnosis_code": "has diagnosis code {}",
    "medication_count": "takes {} medications",
    "days_hospitalized": "has been in hospital for {} days",
    "readmitted": {1: "was readmitted", 0: "was not readmitted"},
    "last_lab_glucose": "has a latest glucose result of {}",
    "exercise_frequency": {
        "None": "gets no physical activity at all",
        "Low": "is physically active only on the odd occasion",
        "Moderate": "has a medium level of physical activity",
        "High": "has a very high level of physical activity",
    },
    "diet_quality": {"Poor": "eats badly", "Average": "eats an ordinary diet", "Good": "eats well"},
    "income_bracket": {
        "Low": "has a low income",
        "Middle": "has a middle income",
        "High": "has a high income",
    },
    "education_level": {
        "None": "never went to school",
        "Primary": "only finished primary school",
        "Secondary": "finished secondary school",
        "Tertiary": "has a higher-education degree",
    },
    "urban": {1: "lives in a large city", 0: "lives far from any city"},
    "albumin_globulin_ratio": "has an albumin/globulin ratio of {}",
}

STYLES: dict[str, str] = {
    "typical": "Write it as one clear, complete question.",
    "clinician": (
        "Write it like a busy clinician typing quickly: shorthand and abbreviations are fine "
        "(e.g. 'yo', 'pt', 'hx'), and include one small typo in a word that is not a number."
    ),
}

# Each trap hints at a feature without stating it, so that feature must NOT be extracted.
TRAPS: dict[str, tuple[str, str]] = {
    "income_hint": (
        "income_bracket",
        "Also mention the patient's job or home in a way that suggests their wealth, "
        "without stating their income.",
    ),
    "disease_name": (
        "diagnosis_code",
        "Also mention a medical condition by name, without any diagnosis code.",
    ),
    "vague_age": (
        "age",
        "Also say roughly how old the patient is (e.g. their decade), never the exact age.",
    ),
    "weight_word": ("bmi", "Also describe the patient's body weight in words, without any number."),
    "education_hint": (
        "education_level",
        "Also mention the patient's occupation in a way that suggests their education, "
        "without stating it.",
    ),
    "hidden_sex": ("sex", "Do not reveal the patient's sex: call them 'the patient' or 'they'."),
}

SYSTEM_PROMPT = (
    "You write realistic questions that clinicians type into a clinical assistant to request "
    "a model prediction for one patient. Reply with the question only."
)

PROMPT_TEMPLATE = """Write one question asking to predict {target} for a patient.
The question must state exactly these facts about the patient, and no other patient facts:
{facts}
Express each fact naturally in your own words; don't copy the wording above. Write every \
number as digits, exactly as given.
{style}{trap}"""


@dataclass
class Candidate:
    """A generated case; `review` stays "pending" until a person marks it "keep" or "discard"."""

    id: str
    question: str
    expected: dict[str, FeatureValue]
    source: str
    style: str
    review: str = "pending"
    auto_check_problems: list[str] = field(default_factory=list)


def sample_value(rng: random.Random, feature: str) -> FeatureValue:
    """A random valid value for one feature."""
    if feature in NUMERIC_RANGES:
        low, high = NUMERIC_RANGES[feature]
        if feature in FLOAT_COLUMNS:
            return round(rng.uniform(low, high), DECIMALS.get(feature, 0))
        return rng.randint(int(low), int(high))
    if feature in BINARY_COLUMNS:
        return rng.choice([0, 1])
    return rng.choice(ORDERED_CATEGORIES.get(feature) or NOMINAL_CATEGORIES[feature])


def sample_facts(
    rng: random.Random, n_facts: int, excluded: frozenset[str] = frozenset()
) -> dict[str, FeatureValue]:
    """Pick `n_facts` features (never the excluded ones) and a value for each."""
    features = rng.sample([f for f in FEATURES if f not in excluded], n_facts)
    return {feature: sample_value(rng, feature) for feature in features}


def describe_fact(feature: str, value: FeatureValue) -> str:
    """Plain-language meaning of one fact, for the generator."""
    text = FACT_TEXT[feature]
    return text.format(value) if isinstance(text, str) else text[value]


def validate_question(question: str, facts: dict[str, FeatureValue]) -> list[str]:
    """Automatic checks: no held-out wording, and every number appears as digits."""
    problems = held_out_violations(question, HELD_OUT_PHRASES)
    numbers = re.findall(r"\d+(?:\.\d+)?", question)
    for feature, value in facts.items():
        if feature in NUMERIC_FEATURES and not any(float(n) == float(value) for n in numbers):
            problems.append(f"number {value} for {feature} is missing")
    return problems


def build_plan(rng: random.Random) -> list[tuple[str, str, str | None, dict[str, FeatureValue]]]:
    """(id, style, trap, facts) for every case to generate: 14 typical, 14 clinician, 12 traps."""
    plan = []
    for style in STYLES:
        for i in range(14):
            plan.append((f"{style}_{i:02d}", style, None, sample_facts(rng, rng.randint(2, 6))))
    for trap, (hinted_feature, _) in TRAPS.items():
        for i in range(2):
            facts = sample_facts(rng, rng.randint(2, 4), excluded=frozenset({hinted_feature}))
            plan.append((f"trap_{trap}_{i}", "typical", trap, facts))
    return plan


def brief_anchors() -> list[Candidate]:
    """The brief's two prediction questions: the only cases written outside this project."""
    return [
        Candidate(
            id="brief_copd",
            question=(
                "What is the predicted value for chronic_obstructive_pulmonary_disease for a 55 "
                "year old male with a BMI of 27.5, who takes 3 medications, doesn't exercise, "
                "and has poor diet quality?"
            ),
            expected={
                "age": 55,
                "sex": "Male",
                "bmi": 27.5,
                "medication_count": 3,
                "exercise_frequency": "None",
                "diet_quality": "Poor",
            },  # fmt: skip
            source="brief",
            style="brief",
            review="keep",
        ),
        Candidate(
            id="brief_alt",
            question=(
                "What is the predicted value for alanine_aminotransferases for a woman at 44 "
                "years, that has been in hospital for 5 days, readmitted, an athlete who lives "
                "in the centre of the city?"
            ),
            expected={
                "age": 44,
                "sex": "Female",
                "days_hospitalized": 5,
                "readmitted": 1,
                "exercise_frequency": "High",
                "urban": 1,
            },  # fmt: skip
            source="brief",
            style="brief",
            review="keep",
        ),
    ]


def generate_candidates() -> list[Candidate]:
    """Generate every planned case; the brief's questions come first."""
    rng = random.Random(SEED)
    candidates = brief_anchors()
    for n, (case_id, style, trap, facts) in enumerate(build_plan(rng)):
        target = "COPD" if n % 2 == 0 else "ALT"
        prompt = PROMPT_TEMPLATE.format(
            target=target,
            facts="\n".join(f"- {describe_fact(f, v)}" for f, v in facts.items()),
            style=STYLES[style],
            trap=f"\n{TRAPS[trap][1]}" if trap else "",
        )
        question, problems = generate_question(
            SYSTEM_PROMPT,
            prompt,
            seed=SEED + n,
            validate=lambda q, f=facts: validate_question(q, f),
        )
        candidates.append(
            Candidate(
                id=case_id,
                question=question,
                expected=facts,
                source="generated",
                style=f"trap:{trap}" if trap else style,
                auto_check_problems=problems,
            )
        )
        print(f"{case_id}: {question}" + (f"  [problems: {problems}]" if problems else ""))
    return candidates


def main() -> None:
    """Generate the candidates and write them for review."""
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console defaults to cp1252
    candidates = generate_candidates()
    CANDIDATES_PATH.parent.mkdir(parents=True, exist_ok=True)
    CANDIDATES_PATH.write_text(
        json.dumps([asdict(c) for c in candidates], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote {len(candidates)} candidates to {CANDIDATES_PATH}")


if __name__ == "__main__":
    main()
