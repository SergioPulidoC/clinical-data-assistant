from datetime import date
from pathlib import Path

import pytest

from clinical_data_assistant.config import DOCUMENTS_DIR
from clinical_data_assistant.documents.loading import RawNote, deduplicate, load_notes
from clinical_data_assistant.documents.parsing import PREAMBLE, parse_note, split_sections

NOTE = """# Discharge Summary - abc-123

**Date Created:** July 29, 2024

## Patient Information
*   **Name:** Sarah Johnson
*   **Date of Birth:** March 15, 1985
*   **Gender:** Female
*   **Patient ID:** PAT-789012

---

**Chief Complaint:** Abdominal pain and fever

## Diagnosis
*   **Code:** K35.80

### Details
Acute appendicitis.

## Medications
*   **Acetaminophen:** 500 mg
"""


def test_identical_notes_are_kept_once_with_their_copies_listed():
    notes = [RawNote("doc_1", "same"), RawNote("doc_2", "other"), RawNote("doc_3", "same\n")]

    result = deduplicate(notes)

    assert [n.doc_id for n in result.notes] == ["doc_1", "doc_2"]
    assert result.copies == {"doc_1": ("doc_3",), "doc_2": ()}


def test_files_load_in_numeric_order(tmp_path: Path):
    for number in (10, 2, 1):
        (tmp_path / f"medical_document_{number}.md").write_text(str(number), encoding="utf-8")

    assert [n.doc_id for n in load_notes(tmp_path)] == [
        "medical_document_1",
        "medical_document_2",
        "medical_document_10",
    ]


def test_sections_come_from_headers_and_inline_labels():
    sections = split_sections(NOTE)

    assert list(sections) == [
        PREAMBLE,
        "Patient Information",
        "Chief Complaint",
        "Diagnosis",
        "Medications",
    ]
    assert sections["Chief Complaint"] == "Abdominal pain and fever"
    assert "### Details" in sections["Diagnosis"]  # deeper headers stay in their section


def test_metadata_is_read_from_the_text():
    note = parse_note(RawNote("medical_document_1", NOTE))

    assert note.doc_type == "discharge summary"
    assert note.sex == "Female"
    assert note.birth_date == date(1985, 3, 15)
    assert note.created == date(2024, 7, 29)
    assert note.age == 39
    assert note.patient_id == "PAT-789012"


@pytest.mark.parametrize(
    ("text", "age"),
    [
        ("**Date of Birth:** 1985-08-15\n**Date Created:** 2024-08-14", 38),  # day before birthday
        ("**Date of Birth:** March 15, 1985 (39 years old)", 39),  # stated age wins
        ("**Date of Birth**: 1985-03-15", None),  # no note date, so no age
    ],
)
def test_ages_handle_birthdays_and_stated_ages(text, age):
    assert parse_note(RawNote("d", text)).age == age


@pytest.mark.skipif(not DOCUMENTS_DIR.exists(), reason="raw notes not available")
def test_the_real_notes_are_150_unique_documents_copied_7_times():
    result = deduplicate(load_notes())

    assert len(result.notes) == 150
    assert {len(copies) for copies in result.copies.values()} == {6}


def test_divider_lines_are_not_section_content():
    sections = split_sections("## Diagnosis\nAcute MI\n---\n## Medications\nAspirin\n---")

    assert sections == {"Diagnosis": "Acute MI", "Medications": "Aspirin"}
