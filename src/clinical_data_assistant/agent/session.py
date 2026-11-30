"""One conversation with the agent: the messages so far and the last answer, for follow-ups."""

from clinical_data_assistant.agent.agent import Agent, AgentAnswer
from clinical_data_assistant.llm.base import Message


class ChatSession:
    """Answers messages in order, passing each one the conversation before it."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self.history: list[Message] = []
        self.previous: AgentAnswer | None = None

    def ask(self, message: str) -> AgentAnswer:
        """Answer the message as a follow-up to the conversation so far, then remember it."""
        answer = self.agent.answer(message, self.history, self.previous)
        self.previous = answer
        self.history += [
            {"role": "user", "content": message},
            {"role": "assistant", "content": answer.text},
        ]
        return answer

    def reset(self) -> None:
        """Start a new conversation."""
        self.history.clear()
        self.previous = None
