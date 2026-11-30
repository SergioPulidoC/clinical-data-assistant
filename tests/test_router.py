import json
from collections.abc import Sequence

import pytest

from clinical_data_assistant.agent.router import (
    HEALTH_CHECK_SCHEMA,
    ROUTE_SCHEMA,
    Route,
    RoutingError,
    route_question,
    system_prompt,
)
from clinical_data_assistant.evals.routing import RoutingResult, confusion_table, evaluate
from clinical_data_assistant.llm.base import ChatResponse, JsonSchema, LLMClient, Message


class FakeLLM(LLMClient):
    """Replies with the given contents in order, repeating the last one."""

    def __init__(self, *contents: str) -> None:
        self.contents = list(contents)
        self.schemas: list = []

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[JsonSchema] | None = None,
        response_schema: JsonSchema | None = None,
    ) -> ChatResponse:
        self.schemas.append(response_schema)
        content = self.contents.pop(0) if len(self.contents) > 1 else self.contents[0]
        return ChatResponse(content=content)


def test_route_is_read_from_constrained_reply():
    llm = FakeLLM(json.dumps({"route": "table"}))

    assert route_question(llm, "How many smokers?") is Route.TABLE
    assert llm.schemas == [ROUTE_SCHEMA]


@pytest.mark.parametrize("content", ["not json", json.dumps({"route": "web"}), "{}"])
def test_invalid_replies_raise(content):
    with pytest.raises(RoutingError):
        route_question(FakeLLM(content), "anything")


OTHER = json.dumps({"route": "other"})


@pytest.mark.parametrize(
    ("health_reply", "expected"),
    [
        (json.dumps({"about_health": True}), Route.DOCUMENTS),
        (json.dumps({"about_health": False}), Route.OTHER),
        ("not json", Route.OTHER),
    ],
)
def test_other_is_rechecked_for_health(health_reply, expected):
    llm = FakeLLM(OTHER, health_reply)

    assert route_question(llm, "What are the symptoms of seasonal allergies?") is expected
    assert llm.schemas == [ROUTE_SCHEMA, HEALTH_CHECK_SCHEMA]


def test_prompt_describes_every_route():
    prompt = system_prompt()

    assert all(f"- {route.value}:" in prompt for route in Route)
    assert "D1 to D5, codes without names" in prompt


def result(case_id: str, expected: str, predicted: str, source: str = "generated"):
    return RoutingResult(case_id, source, "typical", expected, predicted, 1.0)


def test_evaluation_applies_the_acceptance_criteria():
    results = [result(f"t{i}", "table", "table") for i in range(17)]
    results += [result("b1", "documents", "documents", source="brief")]
    results += [result("x1", "table", "documents"), result("x2", "documents", "table")]

    summary = evaluate(results)

    assert summary["accuracy"] == pytest.approx(0.9)
    assert summary["brief"] == "1/1"
    assert summary["confusions"] == {"documents <-> table": 2}
    assert summary["passes"] is True


def test_a_third_confusion_in_one_pair_fails():
    results = [result(f"t{i}", "table", "table") for i in range(40)]
    results += [result(f"x{i}", "table", "documents") for i in range(3)]

    summary = evaluate(results)

    assert summary["accuracy"] > 0.9
    assert summary["passes"] is False


def test_brief_criterion_is_skipped_when_no_brief_cases():
    summary = evaluate([result("t", "table", "table")])

    assert summary["criteria"]["brief_all_correct"] is None
    assert summary["passes"] is True


def test_confusion_table_counts_expected_against_chosen():
    table = confusion_table([result("a", "table", "documents"), result("b", "table", "table")])

    assert "| table | 1 |  | 1 |  |  |" in table
