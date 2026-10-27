"""Write answers from note excerpts, and check in code that citations and numbers are real."""

import re
from collections.abc import Sequence

from data_doctor.agent.evidence import numbers_in
from data_doctor.documents.index import Hit
from data_doctor.documents.parsing import Note
from data_doctor.llm.base import LLMClient

NOTES_ANSWER_PROMPT = """You answer a clinician's question using only the excerpts of clinical \
notes below. Each excerpt starts with its note id in square brackets.
Rules:
- Use only what the excerpts say; never add facts, doses or names from elsewhere.
- After each fact, cite its note id in square brackets, exactly as given (e.g. [note_id]).
- If several notes match, answer for each note separately; they are different patients.
- If the excerpts only partly answer the question, say what is missing.
Be concise."""

GENERAL_PROMPT = """You are a medical assistant. Answer the question briefly and accurately from \
general medical knowledge, for a clinical analyst. Do not invent patient details."""

_CITATION = re.compile(r"\[([^\[\]]+)\]")


def write_notes_answer(
    client: LLMClient,
    question: str,
    hits: Sequence[Hit],
    notes: dict[str, Note],
    selected_for: str | None = None,
) -> str:
    """The model's answer if its citations and numbers check out, else the excerpts quoted.

    Args:
        selected_for: Who code already restricted the notes to (e.g. "the name Jane Doe"), so
            the model doesn't doubt excerpts that don't repeat the name.
    """
    selected = (
        f"These notes were selected because they match {selected_for}. They may be different "
        "patients who share it, so answer for each note.\n\n"
        if selected_for
        else ""
    )
    response = client.chat(
        [
            {"role": "system", "content": NOTES_ANSWER_PROMPT},
            {
                "role": "user",
                "content": f"Question: {question}\n\n{selected}{_excerpts(hits, notes)}",
            },
        ]
    )
    text = response.content.strip()
    if text and not answer_problems(text, question, hits, notes):
        return text
    return quoted_answer(hits, notes)


def answer_problems(
    text: str, question: str, hits: Sequence[Hit], notes: dict[str, Note]
) -> list[str]:
    """Why an answer can't be trusted: no citation, an unknown or skipped note, or an
    unsupported number.

    Every note the grader kept must be cited: with several, the model tends to answer for one
    and drop the others. Numbers may come from anything the writer was shown: the question,
    each excerpt and its patient's age.
    """
    allowed = {hit.chunk.doc_id for hit in hits}
    cited = set(_CITATION.findall(text))
    problems = []
    if not cited:
        problems.append("no citation")
    else:
        problems += [f"skips note {c}" for c in sorted(allowed - cited)]
    problems += [f"cites unknown note {c}" for c in sorted(cited - allowed)]
    source_numbers = numbers_in(question + "\n" + _excerpts(hits, notes))
    answer_numbers = numbers_in(_CITATION.sub("", text))
    problems += [
        f"number {n:g} isn't in the excerpts"
        for n in answer_numbers
        if not any(abs(n - s) < 1e-9 for s in source_numbers)
    ]
    return problems


def quoted_answer(hits: Sequence[Hit], notes: dict[str, Note]) -> str:
    """A code-written fallback: the relevant excerpts quoted as they are, grouped by note."""
    lines = ["Here is what the matching notes say:"]
    for doc_id in dict.fromkeys(hit.chunk.doc_id for hit in hits):
        note = notes[doc_id]
        patient_id = f", patient ID {note.patient_id}" if note.patient_id else ""
        name = f", named {note.patient_name}" if note.patient_name else ""
        lines.append(f"\n[{doc_id}] {_patient(note)}{patient_id}{name}")
        for hit in hits:
            if hit.chunk.doc_id == doc_id:
                lines.append(f"{hit.chunk.section}:\n{hit.chunk.body}")
    return "\n".join(lines)


def write_general_answer(client: LLMClient, question: str) -> str:
    """An answer from general medical knowledge, for questions the notes don't cover."""
    response = client.chat(
        [{"role": "system", "content": GENERAL_PROMPT}, {"role": "user", "content": question}]
    )
    return response.content.strip()


def _excerpts(hits: Sequence[Hit], notes: dict[str, Note]) -> str:
    blocks = []
    for hit in hits:
        note = notes[hit.chunk.doc_id]
        blocks.append(
            f"[{note.doc_id}] {note.doc_type}, {_patient(note)}\n"
            f"{hit.chunk.section}:\n{hit.chunk.body}"
        )
    return "\n\n".join(blocks)


def _patient(note: Note) -> str:
    """Sex and age only: shown patient IDs made the writer answer "the patient" from one note."""
    sex = note.sex.lower() if note.sex else "patient of unknown sex"
    age = f"{note.age} years old" if note.age is not None else "age unknown"
    return f"{sex}, {age}"
