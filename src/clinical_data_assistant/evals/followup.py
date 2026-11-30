"""Measure whether follow-up messages are answered as the combined question.

The first turn is built by code from its known answer, so a mistake there can't spoil the
follow-up being measured; the follow-up then runs through the real agent. Table follow-ups are
scored by their answer (as in the query eval), prediction follow-ups by the patient facts used.

Usage: python -m clinical_data_assistant.evals.followup [cases.json]
"""

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from clinical_data_assistant.agent.agent import Agent, AgentAnswer
from clinical_data_assistant.agent.extraction import Extraction
from clinical_data_assistant.agent.factory import build_agent
from clinical_data_assistant.agent.prediction import requested_targets
from clinical_data_assistant.agent.router import Route
from clinical_data_assistant.config import EVAL_RESULTS_DIR
from clinical_data_assistant.data.schema import COPD_TARGET
from clinical_data_assistant.evals.followup_generation import CASES_PATH
from clinical_data_assistant.evals.query import answers_match
from clinical_data_assistant.llm.base import Message
from clinical_data_assistant.tools.query_engine import run_query
from clinical_data_assistant.tools.query_spec import parse_spec

# Acceptance criteria, fixed before seeing any results.
MIN_ACCURACY: float = 0.90
MAX_MISSES_PER_KIND: int = 1


@dataclass(frozen=True)
class FollowUpCaseResult:
    """How the agent did on one follow-up."""

    id: str
    kind: str
    message: str
    correct: bool
    expected: str
    actual: str
    reason: str
    seconds: float


def first_turn(agent: Agent, case: dict) -> AgentAnswer:
    """The first answer, built by code from its known result (no LLM involved)."""
    question, expected = case["first_question"], case["first_expected"]
    if case["kind"] != "prediction":
        result = run_query(agent.patients, parse_spec(expected, agent.table), agent.table)
        return AgentAnswer(Route.TABLE, result.description, "", question, query=result)
    predictions = tuple(
        agent.predictor.predict_copd(expected)
        if target == COPD_TARGET
        else agent.predictor.predict_alt(expected)
        for target in requested_targets(question)
    )
    extraction = Extraction(expected, {f: str(v) for f, v in expected.items()}, {})
    return AgentAnswer(
        Route.PREDICTION, "", "", question, predictions=predictions, extraction=extraction
    )


def score(agent: Agent, case: dict, answer: AgentAnswer) -> tuple[bool, str, str, str]:
    """Correct or not, why, and the expected and actual answers in words."""
    if case["kind"] == "prediction":
        expected = case["expected"]
        actual = answer.extraction.values if answer.extraction else {}
        if not answer.predictions:
            return False, "no prediction", str(expected), answer.text[:120]
        same = actual == expected
        return same, "" if same else "different patient facts", str(expected), str(actual)
    truth = run_query(agent.patients, parse_spec(case["expected"], agent.table), agent.table)
    if answer.query is None:
        return False, f"no table answer ({answer.route.value})", truth.description, answer.text
    correct, reason = answers_match(truth, answer.query)
    return correct, reason, truth.description, answer.query.description


def run(agent: Agent, cases: Sequence[dict]) -> list[FollowUpCaseResult]:
    """Answer every follow-up after its first turn."""
    results = []
    for case in cases:
        previous = first_turn(agent, case)
        history: list[Message] = [
            {"role": "user", "content": case["first_question"]},
            {"role": "assistant", "content": previous.text},
        ]
        start = time.perf_counter()
        answer = agent.answer(case["message"], history, previous)
        seconds = time.perf_counter() - start
        correct, reason, expected, actual = score(agent, case, answer)
        results.append(
            FollowUpCaseResult(
                case["id"],
                case["kind"],
                case["message"],
                correct,
                expected,
                actual,
                reason,
                seconds,
            )  # fmt: skip
        )
    return results


def evaluate(results: Sequence[FollowUpCaseResult]) -> dict:
    """Accuracy overall and per follow-up type, and whether the criteria pass."""
    accuracy = sum(r.correct for r in results) / len(results)
    kinds = sorted({r.kind for r in results})
    misses = {k: sum(not r.correct for r in results if r.kind == k) for k in kinds}
    criteria = {
        f"accuracy_at_least_{MIN_ACCURACY:.0%}": accuracy >= MIN_ACCURACY,
        f"at_most_{MAX_MISSES_PER_KIND}_miss_per_type": max(misses.values()) <= MAX_MISSES_PER_KIND,
    }
    return {
        "accuracy": accuracy,
        "by_kind": {
            k: f"{sum(r.correct for r in results if r.kind == k)}/"
            f"{sum(r.kind == k for r in results)}"
            for k in kinds
        },
        "criteria": criteria,
        "passes": all(criteria.values()),
        "mean_seconds": sum(r.seconds for r in results) / len(results),
    }


def main(path: Path) -> None:
    """Run the follow-up eval and print the results."""
    sys.stdout.reconfigure(encoding="utf-8")
    cases = json.loads(path.read_text(encoding="utf-8"))
    results = run(build_agent(), cases)
    summary = evaluate(results)
    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = EVAL_RESULTS_DIR / f"{path.stem}_results.json"
    payload = {"summary": summary, "cases": [asdict(r) for r in results]}
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"## follow-ups ({len(cases)} cases): accuracy {summary['accuracy']:.1%}")
    print(f"By type: {summary['by_kind']}")
    print(f"Criteria: {summary['criteria']} -> {'PASS' if summary['passes'] else 'FAIL'}")
    for r in results:
        if not r.correct:
            print(f"  wrong: {r.id} {r.message!r} ({r.reason})")
            print(f"    expected: {r.expected}\n    got:      {r.actual}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="?", type=Path, default=CASES_PATH)
    main(parser.parse_args().cases)
