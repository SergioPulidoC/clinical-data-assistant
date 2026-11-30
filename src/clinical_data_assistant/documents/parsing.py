"""Split a note into sections and read its metadata (type, sex, age, dates) with plain code."""

import re
from dataclasses import dataclass
from datetime import date

import pandas as pd

from clinical_data_assistant.documents.loading import RawNote

# Section names that some notes write as an inline bold label ("**Chief Complaint:** ...").
INLINE_SECTIONS: frozenset[str] = frozenset(
    {
        "chief complaint", "history of present illness", "past medical history", "vitals",
        "physical exam", "lab results", "imaging results", "diagnosis", "treatment plan",
        "medications", "follow-up instructions", "notes",
    }
)  # fmt: skip
DOCUMENT_TYPES: tuple[str, ...] = (
    "discharge summary", "lab report", "radiology report", "consultation note",
    "referral letter", "prescription", "follow-up", "medical report",
)  # fmt: skip
PREAMBLE = "Header"

_LEVEL_TWO_HEADER = re.compile(r"^##\s+(.+?)\s*:?\s*$")
_INLINE_LABEL = re.compile(r"^\*\*\s*([^*]+?)\s*:\s*\*\*\s*(.*)$")
_YEARS_OLD = re.compile(r"\((\d{1,3})\s*(?:years?|yrs?|y/?o)\s*old?\)", re.IGNORECASE)


@dataclass(frozen=True)
class Note:
    """A parsed note: its sections in order, and metadata read from the text.

    Attributes:
        sections: Section name -> text; text before the first section is under "Header".
        age: Age in years at the note's date (None if a date couldn't be read).
        patient_id: The patient ID as written. Not unique: some notes about different
            patients share placeholder IDs.
        patient_name: The patient's name (the note's first "Name" field). Also not unique.
    """

    doc_id: str
    title: str
    doc_type: str
    sections: dict[str, str]
    sex: str | None
    birth_date: date | None
    created: date | None
    age: int | None
    patient_id: str | None = None
    patient_name: str | None = None


def parse_note(raw: RawNote) -> Note:
    """Parse one raw note."""
    title = _title(raw.text)
    birth_date = _date(_field(raw.text, "Date of Birth") or _field(raw.text, "DOB"))
    created = _date(_field(raw.text, "Date Created") or _field(raw.text, "Date"))
    return Note(
        doc_id=raw.doc_id,
        title=title,
        doc_type=_doc_type(title),
        sections=split_sections(raw.text),
        sex=_sex(_field(raw.text, "Gender") or _field(raw.text, "Sex")),
        birth_date=birth_date,
        created=created,
        age=_age(raw.text, birth_date, created),
        patient_id=_field(raw.text, "Patient ID"),
        patient_name=_field(raw.text, "Name"),
    )


def split_sections(text: str) -> dict[str, str]:
    """Sections start at "## Name" headers or at known inline labels ("**Diagnosis:** ...").

    Deeper headers ("### ...") stay inside their section; empty sections are dropped.
    """
    sections: dict[str, list[str]] = {PREAMBLE: []}
    current = PREAMBLE
    for line in text.splitlines():
        header = _LEVEL_TWO_HEADER.match(line)
        inline = _INLINE_LABEL.match(line)
        if header:
            current = _unique(sections, header.group(1).strip("*: "))
            continue
        if inline and inline.group(1).lower() in INLINE_SECTIONS:
            current = _unique(sections, inline.group(1))
            line = inline.group(2)
        if line.strip() in {"---", "***", "___"}:
            continue  # horizontal divider lines carry no content
        sections.setdefault(current, []).append(line)
    joined = {name: "\n".join(lines).strip() for name, lines in sections.items()}
    return {name: body for name, body in joined.items() if body}


def _unique(sections: dict[str, list[str]], name: str) -> str:
    """A section name not used yet in this note (a repeated name gets a number)."""
    candidate, n = name, 2
    while candidate in sections:
        candidate, n = f"{name} ({n})", n + 1
    sections[candidate] = []
    return candidate


def _title(text: str) -> str:
    first = next((line for line in text.splitlines() if line.strip()), "")
    return first.lstrip("# ").strip()


def _doc_type(title: str) -> str:
    lowered = title.lower()
    return next((t for t in DOCUMENT_TYPES if t in lowered), "other")


def _field(text: str, label: str) -> str | None:
    """The value after a bold label, with the colon inside or outside the bold markers."""
    pattern = rf"\*\*\s*{re.escape(label)}\s*:?\s*\*\*\s*:?\s*(.+)"
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(1).strip() if match else None


def _date(value: str | None) -> date | None:
    if not value:
        return None
    cleaned = re.sub(r"\(.*?\)", "", value).strip(" *")
    parsed = pd.to_datetime(cleaned, errors="coerce")
    return None if pd.isna(parsed) else parsed.date()


def _sex(value: str | None) -> str | None:
    if not value:
        return None
    lowered = value.lower()
    if lowered.startswith(("f", "w")):
        return "Female"
    if lowered.startswith("m"):
        return "Male"
    return None


def _age(text: str, birth_date: date | None, created: date | None) -> int | None:
    """Age stated in the note ("(39 years old)"), else computed from birth and note dates."""
    stated = _YEARS_OLD.search(text)
    if stated:
        return int(stated.group(1))
    if birth_date is None or created is None:
        return None
    before_birthday = (created.month, created.day) < (birth_date.month, birth_date.day)
    return created.year - birth_date.year - before_birthday
