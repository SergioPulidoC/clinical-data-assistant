"""Generate eval questions label-first: code fixes the answer, an LLM writes a matching question."""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from clinical_data_assistant.agent.evidence import normalize, plain_punctuation
from clinical_data_assistant.llm.ollama_client import OllamaClient

GENERATOR_MODEL: str = "gpt-oss:20b"  # must differ from the model being evaluated
GENERATION_TEMPERATURE: float = 0.8  # variety across questions; each call still has a fixed seed

QUESTION_SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}},
    "required": ["question"],
}

Validator = Callable[[str], list[str]]

# A quoted example in a prompt; an apostrophe followed by a letter ("doesn't") is part of a word.
QUOTED_PHRASE = re.compile(r"(?<![a-z])'((?:[^']|'(?=[a-z]))+)'")

# How a generated question is written.
STYLES: dict[str, str] = {
    "typical": "Write it as one clear, complete question.",
    "clinician": (
        "Write it like a busy clinician typing quickly: shorthand and abbreviations are fine "
        "(e.g. 'yo', 'pt', 'hx'), and include one small typo in a word that is not a number."
    ),
}


@dataclass
class Candidate:
    """A case for review; `review` stays "pending" until a person marks it "keep" or "discard"."""

    id: str
    question: str
    expected: Any
    source: str
    style: str
    review: str = "pending"
    auto_check_problems: list[str] = field(default_factory=list)
    stratum: str = ""  # optional key for the dev/test split; defaults to `expected`


def round_path(path: Path, round_: int) -> Path:
    """Round 1 uses the given file; a fresh round N (a new test set) gets "<stem>_rN"."""
    return path if round_ == 1 else path.with_stem(f"{path.stem}_r{round_}")


def round_rng_seed(round_: int, seed: int) -> int | str:
    """Round 1 keeps the original seed (so its cases replay); later rounds get their own."""
    return seed if round_ == 1 else f"{seed}-round-{round_}"


def write_candidates(candidates: Sequence[Candidate], path: Path) -> None:
    """Save candidates as JSON for a person to review."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps([asdict(c) for c in candidates], indent=2, ensure_ascii=False)
    path.write_text(payload, encoding="utf-8")
    print(f"Wrote {len(candidates)} candidates to {path}")


def held_out_violations(text: str, phrases: Sequence[str]) -> list[str]:
    """Phrases from the system's prompts that appear in an eval question (whole words only)."""
    text = normalize(text)
    return [
        f"uses prompt wording {phrase!r}"
        for phrase in phrases
        if re.search(rf"(?<![\w-]){re.escape(normalize(phrase))}(?![\w-])", text)
    ]


def generate_question(
    system: str,
    prompt: str,
    seed: int,
    validate: Validator,
    attempts: int = 3,
    model: str = GENERATOR_MODEL,
) -> tuple[str, list[str]]:
    """Ask the generator for a question, retrying with a new seed while validation fails.

    Returns the question and the problems still left after the last attempt (empty if valid),
    so a human reviewer sees anything the automatic checks couldn't fix.
    """
    question, problems = "", ["not generated"]
    for attempt in range(attempts):
        client = OllamaClient(model, temperature=GENERATION_TEMPERATURE, seed=seed + 1000 * attempt)
        response = client.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            response_schema=QUESTION_SCHEMA,
        )
        try:
            question = plain_punctuation(json.loads(response.content)["question"]).strip()
        except (json.JSONDecodeError, KeyError, TypeError):
            question, problems = "", ["generator reply was not valid JSON"]
            continue
        problems = validate(question)
        if not problems:
            break
    return question, problems
