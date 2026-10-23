"""Decide which source can answer a question: the table, the models, the notes, or none."""

import json
from enum import Enum

from data_doctor.llm.base import JsonSchema, LLMClient


class Route(str, Enum):
    """Where a question gets answered."""

    TABLE = "table"
    PREDICTION = "prediction"
    DOCUMENTS = "documents"
    OTHER = "other"


# What each source contains. Deliberately no example questions, so no wording leaks into evals.
ROUTE_DESCRIPTIONS: dict[Route, str] = {
    Route.TABLE: (
        "A table with one row per patient (10,000 patients) and these columns only: age, sex, "
        "BMI, smoker, diagnosis code (D1 to D5, codes without names), number of medications, "
        "days in hospital, readmitted, latest glucose, albumin/globulin ratio, exercise "
        "frequency, diet quality, income bracket, education level, urban or rural, COPD class "
        "and ALT. Choose it to count, average, compare, rank or chart patients using these "
        "columns."
    ),
    Route.PREDICTION: (
        "Trained models that estimate the COPD class or the ALT value for one patient described "
        "by the table's columns. Choose it when the user wants an estimate, prediction, risk or "
        "likelihood of COPD or ALT for a described patient."
    ),
    Route.DOCUMENTS: (
        "Clinical notes that are mainly individual patient records (discharge summaries, lab "
        "reports, consultations, referrals, prescriptions) naming diseases, symptoms, "
        "medications, lab results and treatment plans. Choose it for questions about a specific "
        "patient's history, labs, medications or care; for anything about named conditions, "
        "symptoms, medications, tests or treatments, including general medical knowledge and "
        "clinical guidelines; and for counting or selecting patients by a condition, test or "
        "procedure the table can't express."
    ),
    Route.OTHER: (
        "Only messages with nothing to do with patients, health or medicine: greetings, "
        "questions about the assistant itself, and unrelated requests. A message that mentions "
        "patients, a disease, a symptom, a test, a medication or a treatment is never this."
    ),
}

SYSTEM_PROMPT_TEMPLATE = """You route questions for a clinical assistant. Pick the one source \
that can answer the question.

Sources:
{sources}

Reply with the route only."""

ROUTE_SCHEMA: JsonSchema = {
    "type": "object",
    "properties": {"route": {"type": "string", "enum": [route.value for route in Route]}},
    "required": ["route"],
}


class RoutingError(ValueError):
    """Raised when the model's reply isn't a valid route."""


def system_prompt() -> str:
    """The routing instructions with one description per source."""
    sources = "\n".join(f"- {route.value}: {text}" for route, text in ROUTE_DESCRIPTIONS.items())
    return SYSTEM_PROMPT_TEMPLATE.format(sources=sources)


def route_question(client: LLMClient, question: str) -> Route:
    """Ask the model which source answers the question; the schema allows only valid routes.

    Raises:
        RoutingError: If the reply isn't JSON with a known route.
    """
    response = client.chat(
        [{"role": "system", "content": system_prompt()}, {"role": "user", "content": question}],
        response_schema=ROUTE_SCHEMA,
    )
    try:
        return Route(json.loads(response.content)["route"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise RoutingError(f"Not a valid route: {response.content[:200]!r}") from exc
