"""An in-memory vector index over note chunks: embed once, then search by cosine similarity."""

import hashlib
import json
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clinical_data_assistant.documents.chunks import Chunk
from clinical_data_assistant.llm.base import Embedder

# Qwen3-Embedding is trained with an instruction before queries (not before documents).
QUERY_INSTRUCTION = (
    "Instruct: Given a clinician's question, retrieve sections of clinical notes that answer "
    "it\nQuery: "
)
EMBED_BATCH_SIZE: int = 64


@dataclass(frozen=True)
class Hit:
    """A chunk and how similar it is to the query (cosine similarity, -1 to 1)."""

    chunk: Chunk
    score: float


class VectorIndex:
    """Chunks and their unit-length embeddings; search is a dot product."""

    def __init__(self, chunks: Sequence[Chunk], vectors: np.ndarray, model: str) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self.chunks = list(chunks)
        self.vectors = vectors
        self.model = model

    @classmethod
    def build(cls, chunks: Sequence[Chunk], embedder: Embedder, model: str) -> "VectorIndex":
        """Embed every chunk (in batches) and normalize the vectors."""
        vectors = []
        for start in range(0, len(chunks), EMBED_BATCH_SIZE):
            batch = chunks[start : start + EMBED_BATCH_SIZE]
            vectors.extend(embedder.embed([chunk.text for chunk in batch]))
        return cls(chunks, _unit_rows(np.array(vectors, dtype=np.float32)), model)

    def search(
        self,
        query: str,
        embedder: Embedder,
        k: int = 8,
        doc_ids: Collection[str] | None = None,
    ) -> list[Hit]:
        """The k chunks most similar to the query, optionally only from the given notes."""
        query_vector = _unit_rows(np.array(embedder.embed([QUERY_INSTRUCTION + query])))[0]
        scores = self.vectors @ query_vector
        allowed = np.ones(len(self.chunks), dtype=bool)
        if doc_ids is not None:
            allowed = np.array([chunk.doc_id in doc_ids for chunk in self.chunks])
        ranked = [i for i in np.argsort(-scores) if allowed[i]][:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in ranked]

    def fingerprint(self) -> str:
        """Identifies the model and exact chunk texts, so a saved index is never stale."""
        return content_fingerprint(self.chunks, self.model)

    def save(self, path: Path) -> None:
        """Save the vectors and what they were built from."""
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"model": self.model, "fingerprint": self.fingerprint()}
        np.savez(path, vectors=self.vectors, meta=json.dumps(meta))

    @classmethod
    def load(cls, path: Path, chunks: Sequence[Chunk], model: str) -> "VectorIndex | None":
        """The saved index if it matches these chunks and this model, else None."""
        if not path.exists():
            return None
        with np.load(path) as saved:
            meta = json.loads(str(saved["meta"]))
            if meta.get("fingerprint") != content_fingerprint(chunks, model):
                return None
            return cls(chunks, saved["vectors"], model)


def content_fingerprint(chunks: Sequence[Chunk], model: str) -> str:
    """A hash of the model name and every chunk's id and text."""
    digest = hashlib.sha256(model.encode("utf-8"))
    for chunk in chunks:
        digest.update(chunk.chunk_id.encode("utf-8") + b"\0" + chunk.text.encode("utf-8"))
    return digest.hexdigest()


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)
