"""Interfaces every LLM provider implements (Ollama locally; Bedrock could implement them later)."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

Message = Mapping[str, str]
JsonSchema = Mapping[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """A function call the model asked for."""

    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ChatResponse:
    """The model's reply: text, tool calls, or both."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMClient(Protocol):
    """A chat model that can call tools and follow a JSON schema."""

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[JsonSchema] | None = None,
        response_schema: JsonSchema | None = None,
    ) -> ChatResponse:
        """Send a conversation; with `response_schema`, the reply content is JSON matching it."""
        ...


class Embedder(Protocol):
    """Turns texts into vectors for semantic search."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in the same order."""
        ...
