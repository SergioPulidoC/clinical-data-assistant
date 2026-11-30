"""Turn parsed notes into searchable chunks, each carrying the context it lost when cut out.

A chunk is one section (or one "###" subsection) of one note. Its embedded text starts with
the note's type and diagnoses, so "Medications" of a heart attack note can be found by a
question about heart attack medications ("contextual retrieval").
"""

import re
from dataclasses import dataclass

from clinical_data_assistant.documents.parsing import Note

# A diagnosis line: an ICD-10 code ("I21.0", "E11.9") followed by its description. The
# description must start with a letter: "B12: 250 pg/mL" is a lab value, not a diagnosis.
DIAGNOSIS_LINE = re.compile(r"\b([A-TV-Z]\d{2}(?:\.\d{1,4})?)\**\s*:\**\s*([A-Za-z][^\n*]{2,119})")
# Lab tests named like ICD-10 codes ("B12: Normal" is vitamin B12, not a diagnosis).
LAB_LOOKALIKES: frozenset[str] = frozenset({"B12"})
# The two-line form: "**Code:** E03.9" then "**Description:** Hypothyroidism, unspecified".
CODE_THEN_DESCRIPTION = re.compile(
    r"\*\*Code\**\s*:?\**\s*:?\s*([A-TV-Z]\d{2}(?:\.\d{1,4})?)\s*\n[\s*]*"
    r"\*\*Description\**\s*:?\**\s*:?\s*([A-Za-z][^\n*]{2,119})"
)
_SUBSECTION = re.compile(r"^###\s+(.+?)\s*:?\s*$", re.MULTILINE)
MAX_DIAGNOSES: int = 4
# Where to take a note's context from when it has no ICD-10 codes.
CONTEXT_FALLBACK_SECTIONS: tuple[str, ...] = (
    "Diagnosis",
    "Assessment and Plan",
    "Assessment & Plan",
    "Chief Complaint",
)


@dataclass(frozen=True)
class Chunk:
    """One section or subsection of one note, ready to embed.

    Attributes:
        chunk_id: "<doc_id>#<section>", unique across the collection.
        body: The section's own text (what an answer quotes).
        text: What gets embedded: the note's context line, the section name and the body.
    """

    chunk_id: str
    doc_id: str
    section: str
    body: str
    text: str


def build_chunks(notes: list[Note]) -> list[Chunk]:
    """Chunks for every section and subsection of every note, in note order.

    Nothing is skipped: even contact details can be asked about ("the clinician's email").
    """
    chunks = []
    for note in notes:
        context = note_context(note)
        for section, body in note.sections.items():
            for name, part in _split_subsections(section, body):
                chunks.append(
                    Chunk(
                        chunk_id=f"{note.doc_id}#{name}",
                        doc_id=note.doc_id,
                        section=name,
                        body=part,
                        text=f"{context}\n{name}: {part}",
                    )
                )
    return chunks


def note_diagnoses(note: Note) -> list[tuple[str, str]]:
    """The note's ICD-10 diagnoses as (code, description), found anywhere in it, in order.

    Both formats appear: "I21.0: STEMI..." on one line, and "Code: E03.9" followed by
    "Description: Hypothyroidism" on the next.
    """
    text = "\n".join(note.sections.values())
    found: dict[tuple[str, str], None] = {}
    for match in sorted(
        [*CODE_THEN_DESCRIPTION.finditer(text), *DIAGNOSIS_LINE.finditer(text)],
        key=lambda m: m.start(),
    ):
        if match.group(1)[:3] not in LAB_LOOKALIKES:
            found[(match.group(1), match.group(2).strip())] = None
    return list(found)


def note_context(note: Note) -> str:
    """The note's type and its diagnoses (ICD-10 lines found anywhere in the note).

    Patient IDs are left out: many are long random strings that would dilute the meaning that
    search relies on. Questions about an ID are filtered by code instead.
    """
    diagnoses = [f"{code} {description}" for code, description in note_diagnoses(note)]
    label = note.doc_type.capitalize()
    if diagnoses:
        return label + " · Diagnoses: " + "; ".join(diagnoses[:MAX_DIAGNOSES])
    for source in CONTEXT_FALLBACK_SECTIONS:
        line = _first_line(note, source)
        if line:
            return f"{label} · {source}: {line}"
    return label


def _first_line(note: Note, section: str) -> str | None:
    """The first non-empty line of a section, without Markdown markers, if the note has it."""
    body = next((b for s, b in note.sections.items() if base_section(s) == section), "")
    for line in body.splitlines():
        cleaned = re.sub(r"[*#`]+", "", line).strip(" -:")
        if cleaned:
            return cleaned[:120]
    return None


def base_section(section: str) -> str:
    """The section name without the number added to repeated names ("Notes (2)" -> "Notes")."""
    return re.sub(r" \(\d+\)$", "", section)


def _split_subsections(section: str, body: str) -> list[tuple[str, str]]:
    """The section's text before any "###" heading, then one part per "###" subsection."""
    headings = list(_SUBSECTION.finditer(body))
    if not headings:
        return [(section, body)]
    parts = []
    intro = body[: headings[0].start()].strip()
    if intro:
        parts.append((section, intro))
    for i, heading in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(body)
        text = body[heading.end() : end].strip()
        if text:
            parts.append((f"{section} › {heading.group(1).strip('* ')}", text))
    return parts
