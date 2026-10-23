"""Generate eval questions label-first: code fixes the answer, an LLM writes a matching question."""

import json
import re
from collections.abc import Callable, Sequence

from data_doctor.agent.evidence import normalize, plain_punctuation
from data_doctor.llm.ollama_client import OllamaClient

GENERATOR_MODEL: str = "gpt-oss:20b"  # must differ from the model being evaluated
GENERATION_TEMPERATURE: float = 0.8  # variety across questions; each call still has a fixed seed

QUESTION_SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}},
    "required": ["question"],
}

Validator = Callable[[str], list[str]]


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
        question = plain_punctuation(json.loads(response.content)["question"]).strip()
        problems = validate(question)
        if not problems:
            break
    return question, problems
