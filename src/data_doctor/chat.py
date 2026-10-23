"""Chat with Data Doctor in the terminal; the conversation is kept for follow-up questions.

Usage: python -m data_doctor.chat    (type "reset" to start over, "exit" to quit)
"""

import sys

from data_doctor.agent.agent import AgentAnswer
from data_doctor.agent.factory import build_agent
from data_doctor.llm.base import Message

WELCOME = """Data Doctor is ready. Ask about the patient table, request a COPD or ALT \
prediction, or ask a medical question.
Type "reset" to start a new conversation, "exit" to quit."""
EXIT_WORDS: frozenset[str] = frozenset({"exit", "quit", "bye"})
MAX_TABLE_ROWS: int = 20


def format_answer(message: str, answer: AgentAnswer) -> str:
    """The answer as printed: understood question, text, result table, chart note, source."""
    lines = []
    if answer.question != message:
        lines.append(f"(understood as: {answer.question})")
    lines.append(answer.text)
    if answer.query is not None and len(answer.query.table) > 1:
        lines.append("")
        lines.append(answer.query.table.head(MAX_TABLE_ROWS).to_string(index=False))
    if answer.query is not None and answer.query.chart:
        lines.append("(You asked for a chart: the app draws it; here is the table behind it.)")
    lines.append(f"-- {answer.source}")
    return "\n".join(lines)


def main() -> None:
    """Read messages until the user exits, answering each with the conversation so far."""
    sys.stdout.reconfigure(encoding="utf-8")
    print("Loading data, models and the language model...")
    agent = build_agent()
    print(WELCOME)
    history: list[Message] = []
    previous: AgentAnswer | None = None
    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not message:
            continue
        if message.lower() in EXIT_WORDS:
            break
        if message.lower() == "reset":
            history.clear()
            previous = None
            print("Started a new conversation.")
            continue
        answer = agent.answer(message, history, previous)
        previous = answer
        print(f"\nData Doctor: {format_answer(message, answer)}")
        history += [
            {"role": "user", "content": message},
            {"role": "assistant", "content": answer.text},
        ]
    print("Goodbye!")


if __name__ == "__main__":
    main()
