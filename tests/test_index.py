import re
from collections.abc import Sequence
from datetime import date

import numpy as np
import pytest

from clinical_data_assistant.documents.chunks import (
    Chunk,
    base_section,
    build_chunks,
    note_context,
    note_diagnoses,
)
from clinical_data_assistant.documents.index import VectorIndex
from clinical_data_assistant.documents.parsing import Note
from clinical_data_assistant.llm.base import Embedder

VOCABULARY = ["heart", "attack", "aspirin", "allergies", "pollen", "diabetes", "metformin"]


class WordCountEmbedder(Embedder):
    """A stand-in embedder: one dimension per vocabulary word, counting occurrences."""

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return [
            [float(re.findall(r"[a-z]+", t.lower()).count(word)) for word in VOCABULARY]
            for t in texts
        ]


def note(doc_id: str, sections: dict[str, str]) -> Note:
    return Note(
        doc_id, "Title", "discharge summary", sections, "Female", date(1985, 1, 1), None, 39
    )


NOTES = [
    note(
        "doc_heart",
        {"Header": "id", "Diagnosis": "heart attack", "Medications": "aspirin heart"},
    ),
    note(
        "doc_allergy",
        {"Clinician Information": "Dr. X", "Past Medical History": "pollen allergies"},
    ),
    note("doc_diabetes", {"Treatment Plan": "metformin for diabetes", "Notes (2)": "diabetes"}),
]


def test_every_section_becomes_a_chunk_linked_to_its_note():
    chunks = build_chunks(NOTES)

    assert [c.chunk_id for c in chunks] == [
        "doc_heart#Header",
        "doc_heart#Diagnosis",
        "doc_heart#Medications",
        "doc_allergy#Clinician Information",  # contact details can be asked about too
        "doc_allergy#Past Medical History",
        "doc_diabetes#Treatment Plan",
        "doc_diabetes#Notes (2)",
    ]
    assert all(c.chunk_id.startswith(f"{c.doc_id}#") for c in chunks)
    assert (
        chunks[2].text == "Discharge summary · Diagnosis: heart attack\nMedications: aspirin heart"
    )
    assert base_section("Notes (2)") == "Notes"


def test_every_chunk_carries_the_notes_icd_diagnoses():
    sections = {
        "Medical Summary": "ECG abnormal.\n### Diagnosis\n*   **I21.1:** STEMI of inferior wall"
        "\n### Medications\n*   **Aspirin:** 81 mg",
    }
    chunks = build_chunks([note("doc_mi", sections)])

    assert [c.section for c in chunks] == [
        "Medical Summary",
        "Medical Summary › Diagnosis",
        "Medical Summary › Medications",
    ]
    medications = chunks[-1]
    assert medications.body == "*   **Aspirin:** 81 mg"
    assert medications.text.startswith(
        "Discharge summary · Diagnoses: I21.1 STEMI of inferior wall"
    )


def test_notes_without_codes_fall_back_to_their_chief_complaint():
    context = note_context(note("d", {"Chief Complaint": "**Chest pain** for 2 days"}))

    assert context == "Discharge summary · Chief Complaint: Chest pain for 2 days"


@pytest.fixture
def index() -> VectorIndex:
    return VectorIndex.build(build_chunks(NOTES), WordCountEmbedder(), "fake-model")


def test_search_ranks_the_most_similar_chunks_first(index):
    hits = index.search("heart attack", WordCountEmbedder(), k=3)

    assert {h.chunk.doc_id for h in hits} == {"doc_heart"}
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_search_can_be_limited_to_some_notes(index):
    hits = index.search("heart attack", WordCountEmbedder(), k=5, doc_ids={"doc_diabetes"})

    assert {h.chunk.doc_id for h in hits} == {"doc_diabetes"}


def test_vectors_are_unit_length(index):
    norms = np.linalg.norm(index.vectors, axis=1)

    # The fake embedder gives an all-zero vector to text without vocabulary words; real
    # embeddings never do. Zero vectors are left as they are instead of dividing by zero.
    assert np.allclose(norms[norms > 0], 1.0)


def test_a_saved_index_is_reused_only_for_the_same_chunks_and_model(index, tmp_path):
    path = tmp_path / "index.npz"
    index.save(path)
    chunks = build_chunks(NOTES)

    assert VectorIndex.load(path, chunks, "fake-model") is not None
    assert VectorIndex.load(path, chunks, "another-model") is None
    changed = [*chunks[:-1], Chunk("x#y", "x", "y", "new", "new text")]
    assert VectorIndex.load(path, changed, "fake-model") is None


def test_lab_values_that_look_like_codes_are_not_diagnoses():
    context = note_context(
        note("d", {"Lab Results": "**B12:** 250 pg/mL", "Dx": "E55.9: Vit D low"})
    )

    assert context == "Discharge summary · Diagnoses: E55.9 Vit D low"


def test_two_line_code_and_description_diagnoses_are_found():
    sections = {
        "Diagnosis": "*   **Code**: E03.9\n*   **Description**: Hypothyroidism, unspecified"
    }

    assert note_diagnoses(note("d", sections)) == [("E03.9", "Hypothyroidism, unspecified")]
    assert note_context(note("d", sections)).endswith(
        "Diagnoses: E03.9 Hypothyroidism, unspecified"
    )


def test_patient_ids_stay_out_of_the_embedded_context():
    with_id = Note(**{**note("d", {"Dx": "E55.9: Vit D low"}).__dict__, "patient_id": "PAT-1234"})

    assert note_context(with_id) == "Discharge summary · Diagnoses: E55.9 Vit D low"


def test_vitamin_b12_results_are_not_diagnoses():
    assert note_diagnoses(note("d", {"Lab Results": "**B12:** Normal."})) == []
