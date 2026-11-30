from datetime import date

import numpy as np
import pytest

from clinical_data_assistant.documents.chunks import build_chunks
from clinical_data_assistant.documents.collection import NoteCollection
from clinical_data_assistant.documents.index import VectorIndex
from clinical_data_assistant.documents.parsing import Note
from clinical_data_assistant.evals.grader_eval import GraderCaseResult, evaluate, score_case
from clinical_data_assistant.evals.grader_truth import condition_notes, truth_chunks


def note(doc_id: str, diagnosis: str) -> Note:
    sections = {"Diagnosis": diagnosis, "Medications": "aspirin", "Treatment Plan": "rest"}
    return Note(doc_id, "t", "discharge summary", sections, "Female", date(1980, 1, 1), None, 40)


@pytest.fixture
def collection() -> NoteCollection:
    notes = [
        note("mi_1", "*   **I21.0:** STEMI anterior wall"),
        note("mi_2", "*   **I21.1:** STEMI inferior wall"),
        note("angina", "*   **I20.9:** Angina pectoris"),
    ]
    chunks = build_chunks(notes)
    index = VectorIndex(chunks, np.zeros((len(chunks), 2)), "fake")
    return NoteCollection({n.doc_id: n for n in notes}, chunks, index)


HEART_ATTACK_MEDS = {
    "id": "c",
    "source": "generated",
    "expected": {"kind": "section", "codes": ["I21"], "section": "Medications"},
}


def test_truth_is_the_asked_section_of_notes_with_the_code(collection):
    assert condition_notes(collection, ["I21"]) == {"mi_1", "mi_2"}
    assert truth_chunks(collection, HEART_ATTACK_MEDS["expected"]) == {
        "mi_1#Medications",
        "mi_2#Medications",
    }
    assert truth_chunks(collection, {"kind": "none"}) == set()


def test_mentions_narrows_the_truth_to_sections_that_address_the_condition(collection):
    expected = {**HEART_ATTACK_MEDS["expected"], "section": "Treatment Plan"}

    assert truth_chunks(collection, {**expected, "mentions": "REST"}) == {
        "mi_1#Treatment Plan",
        "mi_2#Treatment Plan",
    }
    assert truth_chunks(collection, {**expected, "mentions": "insulin"}) == set()


def test_keeping_other_sections_of_the_right_notes_is_not_penalized(collection):
    kept = ["mi_1#Medications", "mi_2#Medications", "mi_1#Treatment Plan"]
    candidates = [*kept, "angina#Medications"]

    result = score_case(HEART_ATTACK_MEDS, kept, candidates, collection)

    assert (result.precision, result.recall, result.correct) == (1.0, 1.0, True)


def test_keeping_a_similar_but_wrong_note_lowers_precision(collection):
    kept = ["mi_1#Medications", "mi_2#Medications", "angina#Medications"]

    result = score_case(HEART_ATTACK_MEDS, kept, kept, collection)

    assert result.precision == pytest.approx(2 / 3)
    assert not result.correct


def test_recall_only_counts_truth_chunks_that_were_retrieved(collection):
    candidates = ["mi_1#Medications", "angina#Medications"]  # mi_2 was never retrieved

    result = score_case(HEART_ATTACK_MEDS, ["mi_1#Medications"], candidates, collection)

    assert result.truth_in_candidates == ["mi_1#Medications"]
    assert result.recall == 1.0


def test_general_questions_must_keep_nothing(collection):
    case = {"id": "g", "source": "generated", "expected": {"kind": "none"}}

    assert score_case(case, [], ["mi_1#Diagnosis"], collection).correct
    assert not score_case(case, ["mi_1#Diagnosis"], ["mi_1#Diagnosis"], collection).correct


def result(kind: str, precision=None, recall=None, correct=True, source="generated"):
    return GraderCaseResult("x", source, kind, [], [], precision, recall, correct)


def test_evaluation_applies_the_acceptance_criteria():
    results = [
        result("section", 1.0, 1.0),
        result("section", 0.8, 0.9, correct=False),
        result("section", None, None),  # a retrieval miss doesn't count against the grader
        *[result("none") for _ in range(9)],
        result("none", correct=False),
        result("section", 1.0, 1.0, source="brief"),
    ]

    summary = evaluate(results)

    assert summary["precision"] == pytest.approx(0.9)
    assert summary["recall"] == pytest.approx(0.95)
    assert summary["none_correct"] == pytest.approx(0.9)
    assert summary["retrieval_misses"] == 1
    assert summary["passes"] is True
