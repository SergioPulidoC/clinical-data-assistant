"""Run the brief's example questions through the full agent and print the answers.

Usage: python -m data_doctor.evals.brief_check
"""

import sys
import time

from data_doctor.agent.agent import AgentAnswer
from data_doctor.agent.factory import build_agent
from data_doctor.chat import format_answer
from data_doctor.evals.routing_generation import BRIEF_QUESTIONS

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
    first_answer = agent.answer(first)
    history = [
        {"role": "user", "content": first},
        {"role": "assistant", "content": first_answer.text},
    ]
    show(first, first_answer, 0.0)
    start = time.perf_counter()
    show(follow_up, agent.answer(follow_up, history, first_answer), time.perf_counter() - start)


if __name__ == "__main__":
    main()
