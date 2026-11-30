"""Read the clinical notes and drop exact duplicates (the raw set holds 7 copies of each note)."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from clinical_data_assistant.config import DOCUMENTS_DIR


@dataclass(frozen=True)
class RawNote:
    """One note file as written on disk."""

    doc_id: str
    text: str


@dataclass(frozen=True)
class Deduplicated:
    """The unique notes, and for each kept note the ids of its identical copies."""

    notes: tuple[RawNote, ...]
    copies: dict[str, tuple[str, ...]]


def load_notes(directory: Path = DOCUMENTS_DIR) -> list[RawNote]:
    """Every Markdown note, in numeric file order (medical_document_2 before _10)."""
    paths = sorted(directory.glob("*.md"), key=_file_number)
    return [RawNote(path.stem, path.read_text(encoding="utf-8")) for path in paths]


def deduplicate(notes: list[RawNote]) -> Deduplicated:
    """Keep the first note of each identical group (compared after trimming whitespace)."""
    kept: dict[str, RawNote] = {}
    copies: dict[str, list[str]] = {}
    for note in notes:
        digest = hashlib.sha256(note.text.strip().encode("utf-8")).hexdigest()
        if digest in kept:
            copies[kept[digest].doc_id].append(note.doc_id)
        else:
            kept[digest] = note
            copies[note.doc_id] = []
    return Deduplicated(
        notes=tuple(kept.values()),
        copies={doc_id: tuple(ids) for doc_id, ids in copies.items()},
    )


def _file_number(path: Path) -> tuple[int, str]:
    numbers = re.findall(r"\d+", path.stem)
    return (int(numbers[-1]) if numbers else -1, path.stem)
