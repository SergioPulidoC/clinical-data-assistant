from types import SimpleNamespace

from clinical_data_assistant.config import SEED
from clinical_data_assistant.llm.ollama_client import (
    OllamaClient,
    OllamaEmbedder,
    default_think_setting,
)


class FakeOllama:
    """Stands in for ollama.Client and records the keyword arguments of each call."""

    def __init__(self, message: SimpleNamespace | None = None) -> None:
        self.message = message
        self.calls: list[dict] = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(message=self.message)

    def embed(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(embeddings=[[0.1, 0.2], [0.3, 0.4]])


def tool_call(name: str, arguments: dict) -> SimpleNamespace:
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


def test_chat_sends_reproducibility_options_and_schema():
    fake = FakeOllama(SimpleNamespace(content='{"age": 1}', tool_calls=None))
    client = OllamaClient("qwen3:14b", client=fake)

    response = client.chat([{"role": "user", "content": "hi"}], response_schema={"type": "object"})

    call = fake.calls[0]
    assert call["options"] == {"temperature": 0.0, "seed": SEED}
    assert call["format"] == {"type": "object"}
    assert call["think"] is False
    assert call["tools"] is None
    assert response.content == '{"age": 1}'
    assert response.tool_calls == []


def test_tool_calls_are_converted():
    fake = FakeOllama(
        SimpleNamespace(content=None, tool_calls=[tool_call("count", {"smoker": "Yes"})])
    )

    response = OllamaClient("qwen3:8b", client=fake).chat([{"role": "user", "content": "x"}])

    assert response.content == ""
    assert response.tool_calls[0].name == "count"
    assert response.tool_calls[0].arguments == {"smoker": "Yes"}


def test_gpt_oss_can_only_lower_its_reasoning():
    assert default_think_setting("gpt-oss:20b") == "low"
    assert default_think_setting("qwen3:14b") is False


def test_embedder_returns_one_vector_per_text():
    fake = FakeOllama()

    vectors = OllamaEmbedder("embed-model", client=fake).embed(["a", "b"])

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert fake.calls[0] == {"model": "embed-model", "input": ["a", "b"]}
