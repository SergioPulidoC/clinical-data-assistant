"""Compare LLMs on turning questions into prediction features.

Usage: python -m clinical_data_assistant.evals.extraction [model ...]
"""

import argparse
import json
import math
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from clinical_data_assistant.agent.extraction import ExtractionError, extract_features
from clinical_data_assistant.config import EVAL_RESULTS_DIR, EVALS_DIR
from clinical_data_assistant.llm.ollama_client import OllamaClient
from clinical_data_assistant.models.reference import FeatureValue

CASES_PATH: Path = EVALS_DIR / "extraction_cases.json"
RESULTS_DIR: Path = EVAL_RESULTS_DIR
CANDIDATE_MODELS: tuple[str, ...] = ("qwen3:14b", "qwen3:8b", "gpt-oss:20b")


@dataclass(frozen=True)
class Case:
    """A question and the features it should yield."""

    id: str
    question: str
    expected: dict[str, FeatureValue]
    source: str = "handwritten"
    style: str = "typical"


@dataclass(frozen=True)
class CaseResult:
    """What a model extracted for one case, and how long it took."""

    id: str
    expected: dict[str, FeatureValue]
    predicted: dict[str, FeatureValue]
    rejected: dict[str, str]
    seconds: float
    error: str | None = None


def load_cases(path: Path = CASES_PATH) -> list[Case]:
    """Read the test cases from JSON."""
    return [Case(**case) for case in json.loads(path.read_text(encoding="utf-8"))]


def same_value(a: FeatureValue, b: FeatureValue) -> bool:
    """Numbers compare by value (22 == 22.0); everything else exactly."""
    numeric = (int, float)
    if isinstance(a, numeric) and isinstance(b, numeric):
        return math.isclose(a, b)
    return a == b


def count_matches(
    expected: dict[str, FeatureValue], predicted: dict[str, FeatureValue]
) -> tuple[int, int, int]:
    """True positives, false positives (wrong or invented) and false negatives (missed)."""
    correct = sum(1 for f, v in predicted.items() if f in expected and same_value(v, expected[f]))
    return correct, len(predicted) - correct, len(expected) - correct


def summarize(results: Sequence[CaseResult]) -> dict[str, float]:
    """Precision, recall, exact-match rate, rejections, errors and latency over all cases."""
    tp = fp = fn = exact = 0
    for result in results:
        c, p, n = count_matches(result.expected, result.predicted)
        tp, fp, fn = tp + c, fp + p, fn + n
        exact += p == 0 and n == 0 and result.error is None
    seconds = [r.seconds for r in results]
    return {
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "exact_match": exact / len(results),
        "evidence_rejections": sum(len(r.rejected) for r in results),
        "errors": sum(r.error is not None for r in results),
        "mean_seconds": statistics.mean(seconds),
        "max_seconds": max(seconds),
    }


def run_model(model: str, cases: Sequence[Case]) -> list[CaseResult]:
    """Run every case through one model. The first call loads the model and isn't timed."""
    client = OllamaClient(model)
    extract_features(client, cases[0].question)
    results = []
    for case in cases:
        start = time.perf_counter()
        try:
            extraction = extract_features(client, case.question)
            predicted, rejected, error = extraction.values, extraction.rejected, None
        except ExtractionError as exc:
            predicted, rejected, error = {}, {}, str(exc)
        results.append(
            CaseResult(
                case.id, case.expected, predicted, rejected, time.perf_counter() - start, error
            )
        )
    client.unload()
    return results


def format_table(summaries: dict[str, dict[str, float]]) -> str:
    """Markdown table with one row per model."""
    columns = ["Model", "Precision", "Recall", "Exact match", "Evidence rejections", "Errors"]
    columns += ["Mean s", "Max s"]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for model, s in summaries.items():
        lines.append(
            f"| {model} | {s['precision']:.1%} | {s['recall']:.1%} | {s['exact_match']:.1%} "
            f"| {s['evidence_rejections']} | {s['errors']} "
            f"| {s['mean_seconds']:.2f} | {s['max_seconds']:.2f} |"
        )
    return "\n".join(lines)


def main(models: Sequence[str]) -> None:
    """Evaluate each model, save per-case results and print the comparison table."""
    cases = load_cases()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for model in models:
        print(f"Evaluating {model} on {len(cases)} cases...")
        results = run_model(model, cases)
        summaries[model] = summarize(results)
        output = RESULTS_DIR / f"extraction_{model.replace(':', '_')}.json"
        payload = {"summary": summaries[model], "cases": [asdict(r) for r in results]}
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(format_table(summaries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="*", default=list(CANDIDATE_MODELS))
    main(parser.parse_args().models)
