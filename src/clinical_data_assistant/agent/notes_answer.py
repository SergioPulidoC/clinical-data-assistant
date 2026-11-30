"""Answer from the clinical notes: filter by code, search, grade, then answer or explain why not.

Flow: patient conditions (age, sex, ID, name) narrow the notes by code -> search -> the grader
keeps the excerpts that answer the question -> a cited answer, checked by code. If nothing passes:
a general medical question gets a labeled general-knowledge answer; a question about specific
patients gets an honest "no note matches", plus what the notes do contain.
"""

import re
from dataclasses import dataclass

from clinical_data_assistant.agent.grader import grade
from clinical_data_assistant.agent.note_filters import NoteFilter, note_filter
from clinical_data_assistant.agent.notes_writer import write_general_answer, write_notes_answer
from clinical_data_assistant.documents.collection import NoteCollection
from clinical_data_assistant.documents.index import Hit
from clinical_data_assistant.llm.base import Embedder, LLMClient

CANDIDATES: int = 15  # retrieved for the grader to choose from
MAX_EXCERPTS: int = 6  # relevant excerpts passed to the answer
GENERAL_KNOWLEDGE_LABEL = (
    "The clinical notes don't cover this, so this answer comes from general medical "
    "knowledge, not from the documents:"
)
# Notes about different patients (different ages and conditions) share IDs and names.
SHARED_PATIENT_NOTE = (
    "{count} different notes match {who}, and they may describe different patients, so each "
    "note is answered separately{coverage}.\n\n"
)


@dataclass(frozen=True)
class NotesAnswer:
    """The answer and where it comes from.

    Attributes:
        kind: "notes" (cited excerpts), "general" (general knowledge) or "no_match".
        excerpts: The relevant excerpts the answer is built from (empty unless kind is "notes").
    """

    text: str
    kind: str
    excerpts: tuple[Hit, ...]


def answer_from_notes(
    client: LLMClient, embedder: Embedder, collection: NoteCollection, question: str
) -> NotesAnswer:
    """Answer from the notes, or explain honestly why they can't answer."""
    conditions = note_filter(question, collection.patient_ids(), collection.patient_names())
    allowed = None if conditions.is_empty() else conditions.doc_ids(collection.notes.values())
    # For a named patient, every relevant candidate is used (not just 6), so the answer is less
    # likely to miss a note that disagrees.
    named = conditions if conditions.names_patient() else None
    limit = CANDIDATES if named else MAX_EXCERPTS
    relevant, specific = _relevant(client, embedder, collection, question, allowed, limit, named)
    if relevant:
        context = named.selection_note() if named else ""
        text = write_notes_answer(client, question, relevant, collection.notes, context)
        if named and allowed and len(allowed) > 1:
            text = _shared_patient_note(named.identity(), len(allowed), relevant) + text
        return NotesAnswer(text, "notes", tuple(relevant))
    if conditions.names_patient():
        return NotesAnswer(_no_patient_match(conditions.identity(), allowed), "no_match", ())
    if specific or not conditions.is_empty():
        text = _no_match(client, embedder, collection, question, conditions)
        return NotesAnswer(text, "no_match", ())
    general = write_general_answer(client, question)
    return NotesAnswer(f"{GENERAL_KNOWLEDGE_LABEL}\n\n{general}", "general", ())


def _relevant(
    client: LLMClient,
    embedder: Embedder,
    collection: NoteCollection,
    question: str,
    allowed: set[str] | None,
    limit: int = MAX_EXCERPTS,
    named: NoteFilter | None = None,
) -> tuple[list[Hit], bool]:
    """The excerpts the grader keeps (at most `limit`), and whether the question is about
    specific patients.

    For a patient named by ID or name, the search leaves the ID and name out (code already used
    them, and a long ID would outweigh the rest of the question), and every matching note takes
    its turn, so one note's sections can't crowd out another's.
    """
    if allowed is not None and not allowed:
        return [], True
    if named is None:
        hits = collection.index.search(question, embedder, k=CANDIDATES, doc_ids=allowed)
    else:
        every = collection.index.search(
            _without_identity(question, named), embedder, k=len(collection.chunks), doc_ids=allowed
        )
        hits = take_turns(every, CANDIDATES)
    grading = grade(client, question, hits)
    return grading.relevant[:limit], grading.about_specific_patients


def take_turns(hits: list[Hit], k: int) -> list[Hit]:
    """The best hit of each note, then each note's second best, and so on, up to k hits."""
    by_note: dict[str, list[Hit]] = {}
    for hit in hits:
        by_note.setdefault(hit.chunk.doc_id, []).append(hit)
    turns = [
        note_hits[rank]
        for rank in range(len(hits))
        for note_hits in by_note.values()
        if rank < len(note_hits)
    ]
    return turns[:k]


def _without_identity(question: str, named: NoteFilter) -> str:
    """The question without the patient ID and name it names."""
    for value in (named.patient_id, named.patient_name):
        if value:
            question = re.sub(re.escape(value), "", question, flags=re.IGNORECASE)
    return question


def _shared_patient_note(who: str, matching: int, relevant: list[Hit]) -> str:
    """Warns that several notes share the ID or name, and how many of them the answer uses."""
    used = len({hit.chunk.doc_id for hit in relevant})
    coverage = "" if used == matching else f"; the answer uses the {used} that answer the question"
    return SHARED_PATIENT_NOTE.format(count=matching, who=who, coverage=coverage)


def _no_patient_match(who: str, allowed: set[str] | None) -> str:
    """Why notes can't answer a question about a patient named by ID or name."""
    if not allowed:
        return f"No clinical note matches {who}."
    return (
        f"The {len(allowed)} note(s) matching {who} don't contain information that answers "
        "this question."
    )


def _no_match(
    client: LLMClient,
    embedder: Embedder,
    collection: NoteCollection,
    question: str,
    conditions: NoteFilter,
) -> str:
    """Say no note matches; if the patient conditions were the reason, say what does exist."""
    if conditions.is_empty():
        return "None of the clinical notes contain information that answers this question."
    unfiltered, _ = _relevant(client, embedder, collection, question, None)
    if not unfiltered:
        return (
            f"None of the clinical notes match this question, for {conditions.describe()} "
            "or for any other patients."
        )
    ages = sorted(
        {a for h in unfiltered if (a := collection.notes[h.chunk.doc_id].age) is not None}
    )
    patients = len({h.chunk.doc_id for h in unfiltered})
    age_range = f"aged {ages[0]}-{ages[-1]}" if len(ages) > 1 else f"aged {ages[0]}" if ages else ""
    return (
        f"No clinical note matches {conditions.describe()}. The notes that do match the rest of "
        f"the question are about {patients} other patient(s) {age_range}, outside that group. "
        "Ask without the age or sex condition to see them."
    ).replace("  ", " ")
