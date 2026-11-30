"""Measure how accurately the router picks the source for each question.

Usage: python -m clinical_data_assistant.evals.routing {dev,test} [model ...]
Iterate prompts against dev; run test once and report it.
"""

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from clinical_data_assistant.agent.router import Route, RoutingError, route_question
from clinical_data_assistant.config import EVAL_RESULTS_DIR, EVALS_DIR, LLM_MODEL
from clinical_data_assistant.llm.ollama_client import OllamaClient

# Acceptance criteria, fixed before seeing any results (see the plan).
MIN_ACCURACY: float = 0.90
MAX_CONFUSIONS_PER_PAIR: int = 2


@dataclass(frozen=True)
class RoutingResult:
    """The route chosen for one case."""

    id: str
    source: str
    style: str
    expected: str
    predicted: str
    seconds: float


def run_model(model: str, cases: Sequence[dict]) -> list[RoutingResult]:
    """Route every case with one model; the first call loads the model and isn't timed."""
    client = OllamaClient(model)
    route_question(client, cases[0]["question"])
    results = []
    for case in cases:
        start = time.perf_counter()
        try:
            predicted = route_question(client, case["question"]).value
        except RoutingError:
            predicted = "error"
        results.append(
            RoutingResult(
                case["id"],
                case["source"],
                case["style"],
                case["expected"],
                predicted,
                time.perf_counter() - start,
            )  # fmt: skip
        )
    client.unload()
    return results


def pair_confusions(results: Sequence[RoutingResult]) -> Counter:
    """Mistakes per unordered pair of routes (A sent to B and B sent to A count together)."""
    return Counter(
        tuple(sorted((r.expected, r.predicted))) for r in results if r.expected != r.predicted
    )


def evaluate(results: Sequence[RoutingResult]) -> dict:
    """Accuracy, brief score, worst confused pair, and whether each criterion passes."""
    accuracy = sum(r.expected == r.predicted for r in results) / len(results)
    brief = [r for r in results if r.source == "brief"]
    brief_correct = sum(r.expected == r.predicted for r in brief)
    confusions = pair_confusions(results)
    worst = max(confusions.values(), default=0)
    criteria = {
        "brief_all_correct": brief_correct == len(brief) if brief else None,
        f"accuracy_at_least_{MIN_ACCURACY:.0%}": accuracy >= MIN_ACCURACY,
        f"no_pair_confused_more_than_{MAX_CONFUSIONS_PER_PAIR}x": worst <= MAX_CONFUSIONS_PER_PAIR,
    }
    return {
        "accuracy": accuracy,
        "brief": f"{brief_correct}/{len(brief)}",
        "confusions": {" <-> ".join(pair): n for pair, n in confusions.most_common()},
        "criteria": criteria,
        "passes": all(v for v in criteria.values() if v is not None),
        "mean_seconds": sum(r.seconds for r in results) / len(results),
    }


def confusion_table(results: Sequence[RoutingResult]) -> str:
    """Markdown confusion matrix: rows are the expected route, columns the chosen one."""
    routes = [route.value for route in Route] + ["error"]
    counts = Counter((r.expected, r.predicted) for r in results)
    lines = [
        "| expected \\ chosen | " + " | ".join(routes) + " |",
        "|---" * (len(routes) + 1) + "|",
    ]
    for expected in routes[:-1]:
        cells = [str(counts[(expected, chosen)] or "") for chosen in routes]
        lines.append(f"| {expected} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(split: str, models: Sequence[str]) -> None:
    """Evaluate each model on the dev or test set and print the results."""
    sys.stdout.reconfigure(encoding="utf-8")
    cases = json.loads((EVALS_DIR / f"routing_{split}.json").read_text(encoding="utf-8"))
    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for model in models:
        results = run_model(model, cases)
        summary = evaluate(results)
        output = EVAL_RESULTS_DIR / f"routing_{split}_{model.replace(':', '_')}.json"
        payload = {"summary": summary, "cases": [asdict(r) for r in results]}
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n## {model} on {split} ({len(cases)} cases)")
        print(f"Accuracy {summary['accuracy']:.1%} | brief {summary['brief']}")
        print(f"Criteria: {summary['criteria']} -> {'PASS' if summary['passes'] else 'FAIL'}")
        print(confusion_table(results))
        for r in results:
            if r.expected != r.predicted:
                print(f"  wrong: {r.id} expected {r.expected}, chose {r.predicted}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("models", nargs="*", default=[LLM_MODEL])
    args = parser.parse_args()
    main(args.split, args.models)
