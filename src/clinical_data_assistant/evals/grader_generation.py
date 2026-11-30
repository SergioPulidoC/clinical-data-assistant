"""Build candidate grader-eval cases label-first, for human review.

Code picks a condition and a section (the truth follows from the notes' diagnosis codes) or a
topic no note diagnoses; the generator model only phrases the question.

Usage: python -m clinical_data_assistant.evals.grader_generation [--round N]
Then review evals/review/grader_candidates.json and run
python -m clinical_data_assistant.evals.review evals/review/grader_candidates.json --split grader
Round 2+ writes a fresh, smaller set (grader_candidates_rN.json) that becomes a new test set.
"""

import argparse
import random
import re
import sys
from pathlib import Path

from clinical_data_assistant.config import EMBEDDING_MODEL, EVALS_DIR, SEED
from clinical_data_assistant.documents.chunks import note_diagnoses
from clinical_data_assistant.documents.collection import NoteCollection, load_collection
from clinical_data_assistant.evals.generation import (
    STYLES,
    Candidate,
    generate_question,
    round_path,
    round_rng_seed,
    write_candidates,
)
from clinical_data_assistant.evals.grader_truth import condition_notes, truth_chunks
from clinical_data_assistant.llm.ollama_client import OllamaEmbedder

CANDIDATES_PATH: Path = EVALS_DIR / "review" / "grader_candidates.json"
SECTION_CASES: dict[str, int] = {"typical": 10, "clinician": 6}
NONE_CASES: dict[str, int] = {"typical": 5, "clinician": 3}
# Fresh test rounds are smaller.
FRESH_SECTION_CASES: dict[str, int] = {"typical": 4, "clinician": 3}
FRESH_NONE_CASES: dict[str, int] = {"typical": 2, "clinician": 2}

# Disease groups (ICD-10 first 3 characters) with 2+ notes; symptom codes (R..) are left out.
CONDITIONS: dict[str, tuple[str, ...]] = {
    "heart attack": ("I21",),
    "type 2 diabetes": ("E11",),
    "iron deficiency anemia": ("D50",),
    "pneumonia": ("J18",),
    "asthma": ("J45",),
    "rheumatoid arthritis": ("M05", "M06"),
    "hypertension": ("I10",),
    "vitamin D deficiency": ("E55",),
    "appendicitis": ("K35",),
    "lupus": ("M32",),
    "hypothyroidism": ("E03",),
    "migraine": ("G43",),
    "acute pancreatitis": ("K85",),
    "hyperlipidemia": ("E78",),
    "bronchitis": ("J40", "J20"),  # unspecified and acute bronchitis
}
SECTIONS: dict[str, str] = {
    "Medications": "the medications",
    "Treatment Plan": "the treatment plan",
    "Lab Results": "the lab results",
    "Imaging Results": "the imaging results",
    "Follow-up Instructions": "the follow-up instructions",
}
# General topics; only those no note diagnoses are used (checked against the notes by code).
GENERAL_TOPICS: tuple[str, ...] = (
    "seasonal allergies", "osteoporosis", "gout", "kidney stones", "influenza vaccination",
    "sleep apnea", "eczema", "glaucoma", "celiac disease", "shingles",
    "urinary tract infections", "atrial fibrillation",
)  # fmt: skip

SYSTEM_PROMPT = (
    "You write realistic questions that clinicians type into a clinical assistant that "
    "searches clinical notes. Reply with the question only, with no notes about it."
)
SECTION_PROMPT = """Write one question asking for {section} of the patient or patients whose \
notes record {condition}. Name the condition in everyday clinical words, never by a code.
{style}"""
NONE_PROMPT = """Write one general medical question about {topic}: its symptoms, causes, \
diagnosis, treatment or prevention. It must not be about any specific patient or their notes.
{style}"""

# The brief's three notes questions: the gold anchor. The diabetes one drops "over 60", which
# the age filter applies before grading.
BRIEF_CASES: dict[str, tuple[str, dict]] = {
    "brief_heart_attack_meds": (
        "What medications was the heart attack patient taking?",
        {"kind": "section", "codes": ["I21"], "section": "Medications"},
    ),
    "brief_allergy_symptoms": (
        "What are the symptoms of seasonal allergies?",
        {"kind": "none"},
    ),
    "brief_diabetic_treatment": (
        "Summarize the treatment plan for diabetic patients.",
        # Only plans that address the diabetes count (a diabetic patient's headache plan doesn't).
        {
            "kind": "section",
            "codes": ["E11"],
            "section": "Treatment Plan",
            "mentions": "diabet|metformin|insulin|glucose|hba1c",
        },
    ),
}
_CODE = re.compile(r"\b[A-TV-Z]\d{2}(?:\.\d+)?\b")


def diagnosed_topics(collection: NoteCollection) -> set[str]:
    """Every word in any note's diagnosis descriptions, lowercased."""
    words: set[str] = set()
    for note in collection.notes.values():
        for _, description in note_diagnoses(note):
            words |= set(re.findall(r"[a-z]+", description.lower()))
    return words


def general_topics(collection: NoteCollection) -> list[str]:
    """Topics none of whose words appears in any diagnosis, so no note answers them."""
    diagnosed = diagnosed_topics(collection)
    return [t for t in GENERAL_TOPICS if not set(re.findall(r"[a-z]+", t)) & diagnosed]


def validate_question(question: str) -> list[str]:
    """Automatic check: the question never names a diagnosis code."""
    return ["names a diagnosis code"] if _CODE.search(question) else []


def generate_candidates(collection: NoteCollection, round_: int = 1) -> list[Candidate]:
    """Brief anchors first, then section cases and general cases."""
    rng = random.Random(round_rng_seed(round_, SEED))
    section_cases = SECTION_CASES if round_ == 1 else FRESH_SECTION_CASES
    none_cases = NONE_CASES if round_ == 1 else FRESH_NONE_CASES
    prefix = "" if round_ == 1 else f"r{round_}_"
    candidates = [
        Candidate(case_id, question, expected, "brief", "brief", "keep", [], expected["kind"])
        for case_id, (question, expected) in BRIEF_CASES.items()
    ]
    usable = [
        (condition, section)
        for condition, codes in CONDITIONS.items()
        for section in SECTIONS
        if condition_notes(collection, codes)
        and truth_chunks(collection, {"kind": "section", "codes": list(codes), "section": section})
    ]
    plan = [("section", style) for style, n in section_cases.items() for _ in range(n)]
    plan += [("none", style) for style, n in none_cases.items() for _ in range(n)]
    topics = general_topics(collection)
    for n, (kind, style) in enumerate(plan):
        if kind == "section":
            condition, section = rng.choice(usable)
            expected = {"kind": "section", "codes": list(CONDITIONS[condition]), "section": section}
            prompt = SECTION_PROMPT.format(
                section=SECTIONS[section], condition=condition, style=STYLES[style]
            )
        else:
            topic = rng.choice(topics)
            expected = {"kind": "none", "topic": topic}
            prompt = NONE_PROMPT.format(topic=topic, style=STYLES[style])
        question, problems = generate_question(
            SYSTEM_PROMPT, prompt, seed=SEED + n + 10_000 * (round_ - 1), validate=validate_question
        )
        case_id = f"{prefix}{kind}_{style}_{n:02d}"
        candidates.append(
            Candidate(case_id, question, expected, "generated", style, "pending", problems, kind)
        )
        print(f"{case_id}: {question}\n    = {expected}")
    return candidates


def main(round_: int) -> None:
    """Generate the candidates and write them for review."""
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console defaults to cp1252
    collection = load_collection(OllamaEmbedder(EMBEDDING_MODEL))
    print("General topics no note diagnoses:", general_topics(collection))
    write_candidates(generate_candidates(collection, round_), round_path(CANDIDATES_PATH, round_))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--round", type=int, default=1, help="2+ builds a fresh test set")
    main(parser.parse_args().round)
