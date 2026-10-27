"""Read patient conditions (age, sex, patient ID) from a question, so code restricts which notes
are searched.

"Diabetic patients over 60" must never be answered from a 45-year-old's note, and "patient
PAT-789012" never from another patient's note: the filters are applied by code before the search,
from metadata parsed out of the notes.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from data_doctor.documents.parsing import Note

_COMPARISON = r"(over|older than|above|more than|at least|under|younger than|below|less than)"
_WHO = r"(?:patients?|people|persons?|women|woman|men|man|individuals|adults|aged?)"
# "patients over 60", "aged under 40", or "over 60 years (old)"
_AGE_PATTERNS = (
    re.compile(rf"\b{_WHO}\s+(?:who\s+are\s+|that\s+are\s+)?{_COMPARISON}\s+(\d{{1,3}})\b", re.I),
    re.compile(
        rf"\b{_COMPARISON}\s+(?:the\s+age\s+of\s+)?(\d{{1,3}})\s*"
        r"(?:years?\s+old|years?\s+of\s+age|yrs?\s+old|y/?o)\b",
        re.I,
    ),
)
_AGE_RANGE = re.compile(r"\baged?\s+(\d{1,3})\s*(?:-|to|and)\s*(\d{1,3})\b", re.I)
_LOWER_WORDS = {"over", "older than", "above", "more than", "at least"}
_INCLUSIVE_WORDS = {"at least"}
# Only explicit words: a pronoun ("she", "his") refers back to a patient, it isn't a filter.
_FEMALE = re.compile(r"\b(women|woman|female|females)\b", re.I)
_MALE = re.compile(r"\b(men|man|male|males)\b", re.I)
# An ID that no note has can only be recognized by the word before it: "id PAT-000",
# "ID: x9", "patient P-12".
# It needs a letter and a digit, as every ID in the notes has: "patient 55 years old" is an age.
_ID_AFTER_WORD = re.compile(
    r"\b(?:id|patient)\b\s*(?:number\s*)?(?:is\s*|:\s*|#\s*)?"
    r"((?=[\w-]*[a-z])(?=[\w-]*\d)[a-z0-9][\w-]*)",
    re.I,
)
_WORD = re.compile(r"[\w-]+")


@dataclass(frozen=True)
class NoteFilter:
    """Conditions a note's patient must meet; None means no condition."""

    min_age: int | None = None  # inclusive
    max_age: int | None = None  # inclusive
    sex: str | None = None
    patient_id: str | None = None

    def is_empty(self) -> bool:
        """True if the question set no patient conditions."""
        return (
            self.min_age is None
            and self.max_age is None
            and self.sex is None
            and self.patient_id is None
        )

    def matches(self, note: Note) -> bool:
        """Whether the note's patient meets every condition (unknown ages never match an age)."""
        if self.sex is not None and note.sex != self.sex:
            return False
        if self.patient_id is not None and not _same_id(note.patient_id, self.patient_id):
            return False
        if self.min_age is None and self.max_age is None:
            return True
        if note.age is None:
            return False
        low_ok = self.min_age is None or note.age >= self.min_age
        high_ok = self.max_age is None or note.age <= self.max_age
        return low_ok and high_ok

    def describe(self) -> str:
        """The conditions in plain words, e.g. "patients over 60" or "women aged 30-40"."""
        who = {"Female": "women", "Male": "men"}.get(self.sex or "", "patients")
        if self.min_age is not None and self.max_age is not None:
            return f"{who} aged {self.min_age}-{self.max_age}"
        if self.min_age is not None:
            return f"{who} aged {self.min_age} or older"
        if self.max_age is not None:
            return f"{who} aged {self.max_age} or younger"
        return who

    def doc_ids(self, notes: Iterable[Note]) -> set[str]:
        """Ids of the notes that meet the conditions."""
        return {note.doc_id for note in notes if self.matches(note)}


def note_filter(question: str, patient_ids: Iterable[str] = ()) -> NoteFilter:
    """Age, sex and patient ID conditions stated in the question; empty if there are none.

    Args:
        question: The user's question.
        patient_ids: The IDs the notes contain; any of them written in the question is a
            condition, even without the word "id" before it.
    """
    min_age = max_age = None
    age_range = _AGE_RANGE.search(question)
    if age_range:
        min_age, max_age = sorted((int(age_range.group(1)), int(age_range.group(2))))
    for pattern in _AGE_PATTERNS:
        for word, number in pattern.findall(question):
            word, age = word.lower(), int(number)
            if word in _LOWER_WORDS:
                min_age = age if word in _INCLUSIVE_WORDS else age + 1
            else:
                max_age = age - 1
    female, male = bool(_FEMALE.search(question)), bool(_MALE.search(question))
    sex = "Female" if female and not male else "Male" if male and not female else None
    return NoteFilter(min_age, max_age, sex, _patient_id(question, patient_ids))


def _patient_id(question: str, patient_ids: Iterable[str]) -> str | None:
    """A known patient ID written as a word of the question, else one written after "id"."""
    words = {word.casefold() for word in _WORD.findall(question)}
    known = next((pid for pid in patient_ids if pid.casefold() in words), None)
    if known is not None:
        return known
    after_word = _ID_AFTER_WORD.search(question)
    return after_word.group(1) if after_word else None


def _same_id(note_id: str | None, wanted: str) -> bool:
    return note_id is not None and note_id.casefold() == wanted.casefold()
