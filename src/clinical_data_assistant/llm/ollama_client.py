"""LLM and embedding clients backed by a local Ollama server."""

from collections.abc import Sequence

import ollama

from clinical_data_assistant.config import SEED
from clinical_data_assistant.llm.base import (
    ChatResponse,
    Embedder,
    JsonSchema,
    LLMClient,
    Message,
    ToolCall,
)

ThinkSetting = bool | str


def default_think_setting(model: str) -> ThinkSetting:
    """Disable hidden reasoning where possible; gpt-oss can only lower it to "low"."""
    return "low" if model.startswith("gpt-oss") else False


class OllamaClient(LLMClient):
    """Chat with an Ollama model. Temperature 0 and a fixed seed keep replies as repeatable as
    the runtime allows (GPU arithmetic can still vary slightly between runs)."""

    def __init__(
        self,
        model: str,
        think: ThinkSetting | None = None,
        temperature: float = 0.0,
        seed: int = SEED,
        keep_alive: str = "15m",
        client: ollama.Client | None = None,
    ) -> None:
        self.model = model
        self.think = default_think_setting(model) if think is None else think
        self.options = {"temperature": temperature, "seed": seed}
        self.keep_alive = keep_alive
        self._client = client or ollama.Client()

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[JsonSchema] | None = None,
        response_schema: JsonSchema | None = None,
    ) -> ChatResponse:
        response = self._client.chat(
            model=self.model,
            messages=list(messages),
            tools=list(tools) if tools else None,
            format=dict(response_schema) if response_schema else None,
            think=self.think,
            options=self.options,
            keep_alive=self.keep_alive,
        )
        message = response.message
        tool_calls = [
            ToolCall(name=call.function.name, arguments=dict(call.function.arguments))
            for call in message.tool_calls or []
        ]
        return ChatResponse(content=message.content or "", tool_calls=tool_calls)

    def unload(self) -> None:
        """Free the model's GPU memory now instead of waiting for keep_alive to expire."""
        self._client.generate(model=self.model, keep_alive=0)


class OllamaEmbedder(Embedder):
    """Embed texts with an Ollama embedding model."""

    def __init__(self, model: str, client: ollama.Client | None = None) -> None:
        self.model = model
        self._client = client or ollama.Client()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        response = self._client.embed(model=self.model, input=list(texts))
        return [list(vector) for vector in response.embeddings]
