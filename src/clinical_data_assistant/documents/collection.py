"""The searchable notes collection: unique parsed notes, their chunks and the vector index.

Usage: python -m clinical_data_assistant.documents.collection    (prebuilds and saves the index)
"""

import time
from dataclasses import dataclass
from pathlib import Path

from clinical_data_assistant.config import ARTIFACTS_DIR, DOCUMENTS_DIR, EMBEDDING_MODEL
from clinical_data_assistant.documents.chunks import Chunk, build_chunks
from clinical_data_assistant.documents.index import VectorIndex
from clinical_data_assistant.documents.loading import deduplicate, load_notes
from clinical_data_assistant.documents.parsing import Note, parse_note
from clinical_data_assistant.llm.base import Embedder
from clinical_data_assistant.llm.ollama_client import OllamaEmbedder

INDEX_PATH: Path = ARTIFACTS_DIR / "notes_index.npz"


@dataclass(frozen=True)
class NoteCollection:
    """Everything needed to search the notes and cite them."""

    notes: dict[str, Note]
    chunks: list[Chunk]
    index: VectorIndex

    def patient_ids(self) -> set[str]:
        """Every patient ID the notes contain."""
        return {note.patient_id for note in self.notes.values() if note.patient_id}

    def patient_names(self) -> set[str]:
        """Every patient name the notes contain."""
        return {note.patient_name for note in self.notes.values() if note.patient_name}


def load_collection(
    embedder: Embedder,
    model: str = EMBEDDING_MODEL,
    directory: Path = DOCUMENTS_DIR,
    index_path: Path = INDEX_PATH,
) -> NoteCollection:
    """Parse the unique notes and load their saved index, rebuilding it if it's missing or stale."""
    notes = [parse_note(raw) for raw in deduplicate(load_notes(directory)).notes]
    chunks = build_chunks(notes)
    index = VectorIndex.load(index_path, chunks, model)
    if index is None:
        index = VectorIndex.build(chunks, embedder, model)
        index.save(index_path)
    return NoteCollection({note.doc_id: note for note in notes}, chunks, index)


def main() -> None:
    """Build (or confirm) the saved index and report its size."""
    start = time.perf_counter()
    collection = load_collection(OllamaEmbedder(EMBEDDING_MODEL))
    print(
        f"{len(collection.notes)} notes, {len(collection.chunks)} chunks indexed with "
        f"{collection.index.model} in {time.perf_counter() - start:.0f}s -> {INDEX_PATH}"
    )


if __name__ == "__main__":
    main()
