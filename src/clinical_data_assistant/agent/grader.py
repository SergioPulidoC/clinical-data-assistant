"""Decide which retrieved chunks actually help answer a question (similar is not relevant)."""

import json
from collections.abc import Sequence
from dataclasses import dataclass

from clinical_data_assistant.documents.index import Hit
from clinical_data_assistant.llm.base import JsonSchema, LLMClient

GRADER_PROMPT = """You check excerpts of clinical notes before they are used to answer a \
question. Each excerpt has a label like C3.

1. relevant: list the labels of the excerpts that directly help answer the question. An \
excerpt about a similar topic that doesn't contain what the question asks for is not \
relevant. A condition mentioned only as past history is not information about that condition. \
List nothing if no excerpt helps.
2. about_specific_patients: true if the question asks about particular patients or their \
records; false if it is a general medical question that any doctor could answer."""


@dataclass(frozen=True)
class Grading:
    """The relevant hits (in search order) and what kind of question it is."""

    relevant: list[Hit]
    about_specific_patients: bool


def label(position: int) -> str:
    """The short label an excerpt gets in the grader prompt (C1, C2, ...)."""
    return f"C{position + 1}"


def grade(client: LLMClient, question: str, hits: Sequence[Hit]) -> Grading:
    """One call for all hits; the schema only allows labels of the hits shown.

    A malformed reply keeps nothing, so nothing unchecked reaches the answer.
    """
    labels = [label(i) for i in range(len(hits))]
    excerpts = "\n\n".join(
        f"[{lbl}] {hit.chunk.text}" for lbl, hit in zip(labels, hits, strict=True)
    )
    response = client.chat(
        [
            {"role": "system", "content": GRADER_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nExcerpts:\n{excerpts}"},
        ],
        response_schema=_schema(labels),
    )
    try:
        reply = json.loads(response.content)
        chosen = set(reply["relevant"])
        specific = bool(reply["about_specific_patients"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return Grading(relevant=[], about_specific_patients=True)
    relevant = [hit for lbl, hit in zip(labels, hits, strict=True) if lbl in chosen]
    return Grading(relevant=relevant, about_specific_patients=specific)


def _schema(labels: list[str]) -> JsonSchema:
    items: dict = {"type": "string", "enum": labels} if labels else {"type": "string"}
    return {
        "type": "object",
        "properties": {
            "relevant": {"type": "array", "items": items, "maxItems": len(labels)},
            "about_specific_patients": {"type": "boolean"},
        },
        "required": ["relevant", "about_specific_patients"],
    }
