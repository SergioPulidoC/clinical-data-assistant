import json
from collections.abc import Sequence

import pytest

from clinical_data_assistant.agent.extraction import (
    ExtractionError,
    extract_features,
    extraction_schema,
    system_prompt,
)
from clinical_data_assistant.data.schema import FEATURES
from clinical_data_assistant.llm.base import ChatResponse, JsonSchema, LLMClient, Message


class FakeLLM(LLMClient):
    """Returns a canned reply and records what it was asked."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[dict] = []

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[JsonSchema] | None = None,
        response_schema: JsonSchema | None = None,
    ) -> ChatResponse:
        self.calls.append({"messages": messages, "response_schema": response_schema})
        return ChatResponse(content=self.content)


def reply(*items: tuple[str, object, str]) -> FakeLLM:
    attributes = [{"attribute": a, "value": v, "evidence": e} for a, v, e in items]
    return FakeLLM(json.dumps({"attributes": attributes}))


QUESTION = "Predict COPD for a 55 year old male smoker who never exercises."


def item_schemas() -> dict[str, dict]:
    variants = extraction_schema()["properties"]["attributes"]["items"]["anyOf"]
    return {v["properties"]["attribute"]["enum"][0]: v["properties"]["value"] for v in variants}


def test_schema_has_one_item_type_per_feature_with_its_allowed_values():
    values = item_schemas()

    assert set(values) == set(FEATURES)
    assert values["readmitted"]["enum"] == [0, 1]
    assert values["bmi"]["type"] == "number"
    assert values["exercise_frequency"]["enum"] == ["Never", "Low", "Moderate", "High"]


def test_prompt_lists_every_feature_and_the_income_rule():
    prompt = system_prompt()

    assert all(f"- {feature}:" in prompt for feature in FEATURES)
    assert "Never infer it from job, location or lifestyle" in prompt


def test_supported_values_are_kept_and_invented_ones_rejected():
    llm = reply(
        ("age", 55, "55 year old"),
        ("smoker", "Yes", "smoker"),
        ("income_bracket", "High", "rich"),
    )

    extraction = extract_features(llm, QUESTION)

    assert extraction.values == {"age": 55, "smoker": "Yes"}
    assert extraction.evidence["smoker"] == "smoker"
    assert set(extraction.rejected) == {"income_bracket"}
    assert llm.calls[0]["response_schema"] == extraction_schema()
    assert llm.calls[0]["messages"][-1] == {"role": "user", "content": QUESTION}


def test_model_labels_map_back_to_data_values():
    extraction = extract_features(
        reply(("exercise_frequency", "Never", "never exercises")), QUESTION
    )

    assert extraction.values == {"exercise_frequency": "None"}


def test_only_the_first_mention_of_an_attribute_counts():
    extraction = extract_features(reply(("age", 55, "55 year old"), ("age", 60, "55")), QUESTION)

    assert extraction.values == {"age": 55}


def test_empty_list_means_no_features():
    extraction = extract_features(reply(), QUESTION)

    assert extraction.values == {}
    assert extraction.rejected == {}


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        json.dumps({"age": 55}),
        json.dumps({"attributes": [{"attribute": "cholesterol", "value": 1, "evidence": "x"}]}),
    ],
)
def test_malformed_replies_raise(content):
    with pytest.raises(ExtractionError):
        extract_features(FakeLLM(content), QUESTION)
