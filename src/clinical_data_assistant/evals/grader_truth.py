"""The correct grading for an eval case, computed by code from the notes' diagnosis codes.

A "section" case asks for one section (e.g. Medications) of the patients diagnosed with a
condition (e.g. ICD-10 group I21, heart attack): the truth is that section of every note with a
matching code. A "none" case is a general medical question no note answers: the truth is empty.
"""

import re
from collections.abc import Collection

from clinical_data_assistant.documents.chunks import base_section, note_diagnoses
from clinical_data_assistant.documents.collection import NoteCollection


def condition_notes(collection: NoteCollection, code_groups: Collection[str]) -> set[str]:
    """Notes with at least one diagnosis in the given ICD-10 groups (first 3 characters)."""
    return {
        doc_id
        for doc_id, note in collection.notes.items()
        if any(code[:3] in code_groups for code, _ in note_diagnoses(note))
    }


def section_name(chunk_section: str) -> str:
    """The plain section name, also for subsections ("Medical Summary › Medications")."""
    return base_section(chunk_section).split(" › ")[-1]


def truth_chunks(collection: NoteCollection, expected: dict) -> set[str]:
    """Ids of the chunks that answer the case: the asked section of the matching notes.

    An optional "mentions" pattern narrows it to sections that mention it (e.g. only treatment
    plans that address the diabetes, not a diabetic patient's plan for a headache).
    """
    if expected["kind"] == "none":
        return set()
    notes = condition_notes(collection, expected["codes"])
    mentions = re.compile(expected["mentions"], re.IGNORECASE) if "mentions" in expected else None
    return {
        chunk.chunk_id
        for chunk in collection.chunks
        if chunk.doc_id in notes
        and section_name(chunk.section) == expected["section"]
        and (mentions is None or mentions.search(chunk.body))
    }
