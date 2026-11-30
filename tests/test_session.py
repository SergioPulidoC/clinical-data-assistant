from clinical_data_assistant.agent.agent import AgentAnswer
from clinical_data_assistant.agent.router import Route
from clinical_data_assistant.agent.session import ChatSession


class RecordingAgent:
    def __init__(self) -> None:
        self.calls = []

    def answer(self, message, history, previous):
        self.calls.append((message, list(history), previous))
        return AgentAnswer(Route.OTHER, f"answer to {message}", "Source: test", message)


def test_each_message_gets_the_conversation_before_it():
    agent = RecordingAgent()
    session = ChatSession(agent)

    first = session.ask("How many smokers?")
    session.ask("And of those?")

    message, history, previous = agent.calls[1]
    assert history == [
        {"role": "user", "content": "How many smokers?"},
        {"role": "assistant", "content": "answer to How many smokers?"},
    ]
    assert previous is first


def test_reset_starts_a_new_conversation():
    agent = RecordingAgent()
    session = ChatSession(agent)
    session.ask("How many smokers?")

    session.reset()
    session.ask("Hello")

    assert agent.calls[1][1:] == ([], None)
