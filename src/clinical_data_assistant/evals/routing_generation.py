"""Build candidate routing cases label-first, for human review.

Code picks the route and the concrete content of each message (fields, patient facts, topics);
the generator model only phrases it.

Usage: python -m clinical_data_assistant.evals.routing_generation
Then review evals/review/routing_candidates.json and run
python -m clinical_data_assistant.evals.review evals/review/routing_candidates.json --split routing
"""

import random
import re
import sys
from pathlib import Path

from clinical_data_assistant.agent.router import Route, system_prompt
from clinical_data_assistant.config import EVALS_DIR, SEED
from clinical_data_assistant.evals.extraction_generation import describe_fact, sample_facts
from clinical_data_assistant.evals.generation import (
    QUOTED_PHRASE,
    STYLES,
    Candidate,
    generate_question,
    held_out_violations,
    write_candidates,
)

CANDIDATES_PATH: Path = EVALS_DIR / "review" / "routing_candidates.json"
CASES_PER_STYLE: dict[str, int] = {"typical": 6, "clinician": 5, "borderline": 4}

# The table's fields with their real values, so generated questions never invent new ones.
TABLE_FIELDS: dict[str, str] = {
    "age": "age in years (18-89)",
    "sex": "sex (male or female)",
    "bmi": "BMI",
    "smoker": "smoker (yes or no)",
    "diagnosis": "diagnosis code (D1, D2, D3, D4 or D5)",
    "medications": "number of medications",
    "days": "days in hospital",
    "readmitted": "readmitted (yes or no)",
    "glucose": "latest glucose",
    "ag_ratio": "albumin/globulin ratio",
    "exercise": "exercise level (none, low, moderate or high)",
    "diet": "diet quality (poor, average or good)",
    "income": "income bracket (low, middle or high)",
    "education": "education level (none, primary, secondary or tertiary)",
    "urban": "lives in a city or not (yes or no)",
    "copd": "COPD class (A, B, C or D)",
    "alt": "ALT level",
}
TABLE_OPERATIONS: tuple[str, ...] = (
    "count patients matching some values of",
    "average one field across groups defined by",
    "compare two groups of patients on",
    "give the share (percentage) of patients by",
    "find the most common value of",
    "chart the distribution of",
)
NOTE_TOPICS: tuple[str, ...] = (
    "asthma", "hypertension", "appendicitis", "migraine", "iron deficiency anemia",
    "a heart attack", "pneumonia", "type 2 diabetes", "hypothyroidism", "a kidney stone",
    "atrial fibrillation", "a broken wrist", "seasonal allergies", "gout", "depression",
    "an antibiotic prescription", "a statin prescription", "a chest X-ray", "a blood count",
)  # fmt: skip
OTHER_TOPICS: tuple[str, ...] = (
    "a greeting", "what the assistant can do", "the weather", "setting a meeting reminder",
    "resetting a password", "the cafeteria menu", "parking at the hospital", "a joke",
    "writing an email to a colleague", "the visiting hours", "booking a meeting room",
)  # fmt: skip

SYSTEM_PROMPT = (
    "You write realistic messages that clinical analysts type into a clinical assistant. "
    "Each message is one short request (one or two sentences). Reply with the message only, "
    "with no notes about it."
)

# Borderline messages imitate another route while still belonging to their own.
BORDERLINE: dict[Route, str] = {
    Route.TABLE: "Make it sound clinical, but use only the listed fields and values.",
    Route.PREDICTION: (
        "Do not use the words 'predict' or 'prediction'; ask about the patient's expected "
        "level, risk or likelihood instead."
    ),
    Route.DOCUMENTS: (
        "Phrase it as a counting or filtering question about patients, selecting them by "
        "that topic (something the patient table doesn't record)."
    ),
    Route.OTHER: (
        "Make it about the hospital or the user's work, but not about patient data, clinical "
        "notes or medical knowledge."
    ),
}

# The brief's own example questions: the gold anchor, written outside this project.
BRIEF_QUESTIONS: dict[str, tuple[str, Route]] = {
    "brief_predict_copd": (
        "What is the predicted value for chronic_obstructive_pulmonary_disease for a 55 year old "
        "male with a BMI of 27.5, who takes 3 medications, doesn't exercise, and has poor diet "
        "quality?",
        Route.PREDICTION,
    ),
    "brief_predict_alt": (
        "What is the predicted value for alanine_aminotransferases for a woman at 44 years, "
        "that has been in hospital for 5 days, readmitted, an athlete who lives in the centre "
        "of the city?",
        Route.PREDICTION,
    ),
    "brief_smokers": ("How many smokers are in the dataset?", Route.TABLE),
    "brief_males_readmitted": ("How many males older than 40 are readmitted?", Route.TABLE),
    "brief_heart_attack_meds": (
        "What medications was the heart attack patient taking?",
        Route.DOCUMENTS,
    ),
    "brief_five_medications": (
        "How many patients were taking more than 5 medications?",
        Route.TABLE,
    ),
    "brief_allergy_symptoms": ("What are the symptoms of seasonal allergies?", Route.DOCUMENTS),
    "brief_diabetic_treatment": (
        "Summarize the treatment plan for diabetic patients over 60.",
        Route.DOCUMENTS,
    ),
    "brief_lab_comparison": (
        "Compare lab results across readmitted vs non-readmitted patients.",
        Route.TABLE,
    ),
}

# Quoted examples in the router prompt are held out (it has none, so this guards future edits).
HELD_OUT_PHRASES: tuple[str, ...] = tuple(QUOTED_PHRASE.findall(system_prompt()))


def content_brief(rng: random.Random, route: Route, index: int) -> str:
    """What the message must be about, chosen by code so labels are right and topics vary."""
    if route is Route.TABLE:
        fields = rng.sample(sorted(TABLE_FIELDS), rng.randint(1, 3))
        listed = "; ".join(TABLE_FIELDS[f] for f in fields)
        return (
            f"a question about the hospital's patients that asks to {rng.choice(TABLE_OPERATIONS)} "
            f"these fields of the patient table: {listed}. Use only these fields and values."
        )
    if route is Route.PREDICTION:
        target = rng.choice(["the COPD class", "the ALT level"])
        facts = sample_facts(rng, rng.randint(2, 5))
        described = "; ".join(describe_fact(f, v) for f, v in facts.items())
        return (
            f"a request for the model's estimate of {target} for one patient who {described}. "
            "Mention only these patient facts and write numbers as digits."
        )
    if route is Route.DOCUMENTS:
        topic = rng.choice(NOTE_TOPICS)
        if index % 2 == 0:
            return f"a question about what the patients' clinical notes say about {topic}."
        return f"a general medical question about {topic}, not about any specific patient."
    return f"a message about {rng.choice(OTHER_TOPICS)}, with nothing about patients or medicine."


def validate_question(question: str, route: Route) -> list[str]:
    """Automatic checks: no held-out wording, and prediction questions name COPD or ALT."""
    problems = held_out_violations(question, HELD_OUT_PHRASES)
    if route is Route.PREDICTION and not re.search(
        r"copd|alt\b|pulmonary|aminotransferase", question, re.IGNORECASE
    ):
        problems.append("prediction question doesn't name COPD or ALT")
    return problems


def brief_anchors() -> list[Candidate]:
    """The brief's questions, pre-approved since they are the gold anchors."""
    return [
        Candidate(case_id, question, route.value, "brief", "brief", review="keep")
        for case_id, (question, route) in BRIEF_QUESTIONS.items()
    ]


def generate_candidates() -> list[Candidate]:
    """Generate every planned case; the brief's questions come first."""
    rng = random.Random(SEED)
    candidates = brief_anchors()
    n = 0
    for route in Route:
        for style, count in CASES_PER_STYLE.items():
            for i in range(count):
                style_text = BORDERLINE[route] if style == "borderline" else STYLES[style]
                prompt = f"Write one message that is {content_brief(rng, route, i)}\n{style_text}"
                question, problems = generate_question(
                    SYSTEM_PROMPT,
                    prompt,
                    seed=SEED + n,
                    validate=lambda q, r=route: validate_question(q, r),
                )
                case_id = f"{route.value}_{style}_{i:02d}"
                candidates.append(
                    Candidate(
                        case_id, question, route.value, "generated", style, "pending", problems
                    )
                )
                print(f"{case_id}: {question}" + (f"  [problems: {problems}]" if problems else ""))
                n += 1
    return candidates


def main() -> None:
    """Generate the candidates and write them for review."""
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console defaults to cp1252
    write_candidates(generate_candidates(), CANDIDATES_PATH)


if __name__ == "__main__":
    main()
