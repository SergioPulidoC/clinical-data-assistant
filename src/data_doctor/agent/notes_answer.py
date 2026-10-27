"""Answer from the clinical notes: filter by code, search, grade, then answer or explain why not.

Flow: patient conditions (age, sex) narrow the notes by code -> search -> the grader keeps the
excerpts that answer the question -> a cited answer, checked by code. If nothing passes:
a general medical question gets a labeled general-knowledge answer; a question about specific
patients gets an honest "no note matches", plus what the notes do contain.
"""

from dataclasses import dataclass

from data_doctor.agent.grader import grade
from data_doctor.agent.note_filters import NoteFilter, note_filter
from data_doctor.agent.notes_writer import write_general_answer, write_notes_answer
from data_doctor.documents.collection import NoteCollection
from data_doctor.documents.index import Hit
from data_doctor.llm.base import Embedder, LLMClient

CANDIDATES: int = 15  # retrieved for the grader to choose from
MAX_EXCERPTS: int = 6  # relevant excerpts passed to the answer
GENERAL_KNOWLEDGE_LABEL = (
    "The clinical notes don't cover this, so this answer comes from general medical "
    "knowledge, not from the documents:"
)
# Some notes about different patients (different ages, sexes and conditions) share an ID.
SHARED_ID_NOTE = (
    "{count} different notes use patient ID {id}, and they may describe different patients, "
    "so each note is answered separately.\n\n"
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
    patient_ids = {n.patient_id for n in collection.notes.values() if n.patient_id}
    conditions = note_filter(question, patient_ids)
    allowed = None if conditions.is_empty() else conditions.doc_ids(collection.notes.values())
    # Every note with the asked-for ID is used, so the answer can't miss one that disagrees.
    limit = CANDIDATES if conditions.patient_id else MAX_EXCERPTS
    relevant, specific = _relevant(client, embedder, collection, question, allowed, limit)
    if relevant:
        text = write_notes_answer(client, question, relevant, collection.notes)
        if conditions.patient_id and allowed and len(allowed) > 1:
            text = SHARED_ID_NOTE.format(count=len(allowed), id=conditions.patient_id) + text
        return NotesAnswer(text, "notes", tuple(relevant))
    if conditions.patient_id:
        return NotesAnswer(_no_id_match(conditions.patient_id, allowed), "no_match", ())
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
) -> tuple[list[Hit], bool]:
    """The excerpts the grader keeps (at most `limit`), and whether the question is about
    specific patients."""
    if allowed is not None and not allowed:
        return [], True
    hits = collection.index.search(question, embedder, k=CANDIDATES, doc_ids=allowed)
    grading = grade(client, question, hits)
    return grading.relevant[:limit], grading.about_specific_patients


def _no_id_match(patient_id: str, allowed: set[str] | None) -> str:
    """Why notes can't answer a question about one patient ID."""
    if not allowed:
        return f"No clinical note has patient ID {patient_id}."
    return (
        f"The {len(allowed)} note(s) with patient ID {patient_id} don't contain information "
        "that answers this question."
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
