"""Extract patient features from a question, each with the words that justify it."""

import json
from dataclasses import dataclass
from typing import Any

from clinical_data_assistant.agent.evidence import check_evidence
from clinical_data_assistant.data.schema import (
    BINARY_COLUMNS,
    FEATURES,
    FLOAT_COLUMNS,
    INTEGER_COLUMNS,
    NOMINAL_CATEGORIES,
    ORDERED_CATEGORIES,
)
from clinical_data_assistant.llm.base import JsonSchema, LLMClient
from clinical_data_assistant.models.reference import FeatureValue

# A category literally named "None" reads like "not mentioned" to a model, so the model sees
# a clearer label and code maps it back to the data's value.
MODEL_LABELS: dict[str, dict[str, str]] = {
    "exercise_frequency": {"None": "Never"},
    "education_level": {"None": "No formal education"},
}

# How wording maps to each feature. The model reads this in the prompt.
FEATURE_GUIDE: dict[str, str] = {
    "age": "age in years, only if a specific number is given",
    "sex": "'man', 'male', 'he' -> Male; 'woman', 'female', 'she' -> Female",
    "bmi": "body mass index, only if a number is given ('obese' is not a number)",
    "smoker": "'smoker', 'smokes' -> Yes; 'non-smoker', 'never smoked' -> No",
    "diagnosis_code": "only if a code D1-D5 is written. Never infer it from a disease name",
    "medication_count": "number of medications the patient takes",
    "days_hospitalized": "number of days in hospital",
    "readmitted": "1 if readmitted; 0 if explicitly not readmitted",
    "last_lab_glucose": "glucose lab value",
    "exercise_frequency": (
        "'doesn't exercise', 'never exercises', 'sedentary' -> Never; 'rarely' -> Low; "
        "'a few times a week', 'moderately' -> Moderate; 'athlete', 'exercises daily', "
        "'runs every day' -> High"
    ),
    "diet_quality": "Poor, Average or Good, only when the diet is described",
    "income_bracket": (
        "only if income or wealth is explicitly mentioned ('low-income', 'wealthy'). "
        "Never infer it from job, location or lifestyle"
    ),
    "education_level": (
        "'primary' -> Primary; 'high school', 'secondary' -> Secondary; 'university', "
        "'college degree', 'tertiary' -> Tertiary. Never infer it from a job"
    ),
    "urban": "'city', 'city centre', 'downtown' -> 1; 'rural', 'countryside', 'village' -> 0",
    "albumin_globulin_ratio": "albumin/globulin (A/G) ratio",
}

SYSTEM_PROMPT_TEMPLATE = """You extract patient attributes from a clinician's question so a \
prediction model can use them.

Rules:
- List only the attributes the question states or clearly says, in any order. Leave out every \
other attribute. Never guess. If nothing is mentioned, return an empty list.
- For each attribute, copy into "evidence" the exact words from the question that support it.
- Use only the allowed values.

Attributes (name: allowed values; how to read the question):
{attributes}"""


class ExtractionError(ValueError):
    """Raised when the model's reply isn't the JSON the schema asked for."""


@dataclass(frozen=True)
class Extraction:
    """Features found in a question.

    Attributes:
        values: Features whose evidence passed the check.
        evidence: The supporting words for each accepted feature.
        rejected: Features the model filled but whose evidence failed, with the reason.
    """

    values: dict[str, FeatureValue]
    evidence: dict[str, str]
    rejected: dict[str, str]


def value_schema(feature: str) -> dict[str, Any]:
    """JSON schema for one feature's value as the model sees it, derived from the data schema."""
    if feature in BINARY_COLUMNS:
        return {"type": "integer", "enum": [0, 1]}
    if feature in INTEGER_COLUMNS:
        return {"type": "integer"}
    if feature in FLOAT_COLUMNS:
        return {"type": "number"}
    categories = ORDERED_CATEGORIES.get(feature) or NOMINAL_CATEGORIES[feature]
    labels = MODEL_LABELS.get(feature, {})
    return {"type": "string", "enum": [labels.get(c, c) for c in categories]}


def extraction_schema() -> JsonSchema:
    """A list of found attributes, so the model can report them in any order.

    Ollama enforces schemas with a grammar that only allows object keys in schema order; a
    dictionary keyed by feature made models drop attributes mentioned "out of order".
    """
    item_schemas = [
        {
            "type": "object",
            "properties": {
                "attribute": {"type": "string", "enum": [feature]},
                "value": value_schema(feature),
                "evidence": {"type": "string"},
            },
            "required": ["attribute", "value", "evidence"],
        }
        for feature in FEATURES
    ]
    return {
        "type": "object",
        "properties": {"attributes": {"type": "array", "items": {"anyOf": item_schemas}}},
        "required": ["attributes"],
        "additionalProperties": False,
    }


def system_prompt() -> str:
    """The extraction instructions, listing each feature's allowed values and reading guide."""
    lines = []
    for feature in FEATURES:
        schema = value_schema(feature)
        kind = " | ".join(map(str, schema["enum"])) if "enum" in schema else schema["type"]
        lines.append(f"- {feature}: {kind}; {FEATURE_GUIDE[feature]}")
    return SYSTEM_PROMPT_TEMPLATE.format(attributes="\n".join(lines))


def extract_features(
    client: LLMClient, question: str, evidence_text: str | None = None
) -> Extraction:
    """Ask the model for features, then keep only those whose evidence passes the check.

    `evidence_text` is what the user actually wrote (e.g. all their messages, when `question`
    is a rewritten follow-up); it defaults to the question itself.

    Raises:
        ExtractionError: If the reply isn't valid JSON for the extraction schema.
    """
    response = client.chat(
        [{"role": "system", "content": system_prompt()}, {"role": "user", "content": question}],
        response_schema=extraction_schema(),
    )
    try:
        raw = json.loads(response.content)
    except json.JSONDecodeError as exc:
        raise ExtractionError(f"Model reply is not JSON: {response.content[:200]!r}") from exc
    return verify_extraction(evidence_text or question, raw)


def verify_extraction(question: str, raw: dict[str, Any]) -> Extraction:
    """Split the model's raw output into accepted values and rejected ones.

    Raises:
        ExtractionError: If an item is malformed or names an unknown attribute.
    """
    items = raw.get("attributes")
    if not isinstance(items, list):
        raise ExtractionError(f"Expected an 'attributes' list, got: {raw!r}")
    values, evidence, rejected = {}, {}, {}
    for item in items:
        feature = item.get("attribute") if isinstance(item, dict) else None
        if feature not in FEATURES or "value" not in item:
            raise ExtractionError(f"Malformed attribute: {item!r}")
        if feature in values or feature in rejected:
            continue  # keep the first mention of each attribute
        value = _to_data_value(feature, item["value"])
        reason = check_evidence(question, feature, value, str(item.get("evidence", "")))
        if reason:
            rejected[feature] = reason
        else:
            values[feature] = value
            evidence[feature] = item["evidence"]
    return Extraction(values=values, evidence=evidence, rejected=rejected)


def _to_data_value(feature: str, value: FeatureValue) -> FeatureValue:
    labels = MODEL_LABELS.get(feature, {})
    return next((data for data, label in labels.items() if label == value), value)
