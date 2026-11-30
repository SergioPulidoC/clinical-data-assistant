"""Run the brief's example questions through the full agent and print the answers.

Usage: python -m clinical_data_assistant.evals.brief_check
"""

import sys
import time

from clinical_data_assistant.agent.agent import AgentAnswer
from clinical_data_assistant.agent.factory import build_agent
from clinical_data_assistant.agent.session import ChatSession
from clinical_data_assistant.chat import format_answer
from clinical_data_assistant.evals.routing_generation import BRIEF_QUESTIONS

FOLLOW_UP: tuple[str, str] = (
    "How many patients older than 60 smoke?",
    "And how many of those were readmitted?",
)


def show(question: str, answer: AgentAnswer, seconds: float) -> None:
    """Print one answer with its route and timing, formatted as in the terminal chat."""
    print(f"\n### {question}\n[{answer.route.value}, {seconds:.1f}s]")
    print(format_answer(question, answer))


def main() -> None:
    """Answer each brief question, then a two-turn follow-up."""
    sys.stdout.reconfigure(encoding="utf-8")
    agent = build_agent()
    for question, _ in BRIEF_QUESTIONS.values():
        start = time.perf_counter()
        show(question, agent.answer(question), time.perf_counter() - start)
    first, follow_up = FOLLOW_UP
    session = ChatSession(agent)
    show(first, session.ask(first), 0.0)
    start = time.perf_counter()
    show(follow_up, session.ask(follow_up), time.perf_counter() - start)


if __name__ == "__main__":
    main()
