"""Measure whether the query planner's answers match the true answers.

Answers are compared, not specs: "age > 40" and "age >= 41" are both right.

Usage: python -m clinical_data_assistant.evals.query {dev,test} [model ...]
"""

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import pandas as pd

from clinical_data_assistant.agent.query_planner import plan_query
from clinical_data_assistant.config import EVAL_RESULTS_DIR, EVALS_DIR, LLM_MODEL
from clinical_data_assistant.data.loader import load_patients
from clinical_data_assistant.llm.ollama_client import OllamaClient
from clinical_data_assistant.tools.query_engine import QueryResult, run_query
from clinical_data_assistant.tools.query_spec import QuerySpecError, parse_spec
from clinical_data_assistant.tools.table_schema import TableSchema, patient_table_schema

# Acceptance criteria, fixed before seeing any results (see the plan).
MIN_ACCURACY: float = 0.90
TOLERANCE: float = 1e-3  # results are rounded to 3 decimals


@dataclass(frozen=True)
class QueryCaseResult:
    """How the planner did on one case."""

    id: str
    source: str
    stratum: str
    correct: bool
    expected: str
    actual: str
    reason: str
    seconds: float


def answers_match(expected: QueryResult, actual: QueryResult) -> tuple[bool, str]:
    """The same answer table and the same decision about drawing a chart."""
    if expected.chart != actual.chart:
        return False, f"chart flag differs (expected {expected.chart})"
    return results_match(expected, actual)


def results_match(expected: QueryResult, actual: QueryResult) -> tuple[bool, str]:
    """Same columns, same groups and the same values (within rounding)."""
    left, right = expected.table, actual.table
    if set(left.columns) != set(right.columns):
        return False, f"columns differ: {list(left.columns)} vs {list(right.columns)}"
    if len(left) != len(right):
        return False, f"{len(left)} rows vs {len(right)}"
    left, right = _sorted(left), _sorted(right[left.columns])
    for column in left.columns:
        a, b = left[column], right[column]
        numeric = pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)
        if numeric:
            # Empty groups have no mean (NaN); two NaNs in the same place are the same answer.
            same = ((a - b).abs().le(TOLERANCE) | (a.isna() & b.isna())).all()
        else:
            same = a.astype(str).eq(b.astype(str)).all()
        if not same:
            return False, f"values differ in {column!r}"
    return True, ""


def _sorted(table: pd.DataFrame) -> pd.DataFrame:
    return (
        table.astype({c: str for c in table.columns if not pd.api.types.is_numeric_dtype(table[c])})
        .sort_values(list(table.columns))
        .reset_index(drop=True)
    )


def run_model(
    model: str, cases: Sequence[dict], patients: pd.DataFrame, table: TableSchema
) -> list[QueryCaseResult]:
    """Plan and run every case with one model; the first call loads the model and isn't timed."""
    client = OllamaClient(model)
    plan_query(client, cases[0]["question"], table)
    results = []
    for case in cases:
        truth = run_query(patients, parse_spec(case["expected"], table), table)
        start = time.perf_counter()
        try:
            answer = run_query(patients, plan_query(client, case["question"], table), table)
            correct, reason = answers_match(truth, answer)
            actual = answer.description
        except QuerySpecError as exc:
            correct, reason, actual = False, "invalid spec", str(exc)
        results.append(
            QueryCaseResult(
                case["id"],
                case["source"],
                case.get("stratum", ""),
                correct,
                truth.description,
                actual,
                reason,
                time.perf_counter() - start,
            )  # fmt: skip
        )
    client.unload()
    return results


def evaluate(results: Sequence[QueryCaseResult]) -> dict:
    """Accuracy overall and per complexity, brief score, and whether the criteria pass."""
    accuracy = sum(r.correct for r in results) / len(results)
    brief = [r for r in results if r.source == "brief"]
    strata = sorted({r.stratum for r in results if r.source != "brief"})
    criteria = {
        "brief_all_correct": all(r.correct for r in brief) if brief else None,
        f"accuracy_at_least_{MIN_ACCURACY:.0%}": accuracy >= MIN_ACCURACY,
    }
    return {
        "accuracy": accuracy,
        "brief": f"{sum(r.correct for r in brief)}/{len(brief)}",
        "by_stratum": {
            s: f"{sum(r.correct for r in results if r.stratum == s)}/"
            f"{sum(r.stratum == s for r in results)}"
            for s in strata
        },
        "invalid_specs": sum(r.reason == "invalid spec" for r in results),
        "criteria": criteria,
        "passes": all(v for v in criteria.values() if v is not None),
        "mean_seconds": sum(r.seconds for r in results) / len(results),
    }


def main(split: str, models: Sequence[str]) -> None:
    """Evaluate each model on the dev or test set and print the results."""
    sys.stdout.reconfigure(encoding="utf-8")
    cases = json.loads((EVALS_DIR / f"query_{split}.json").read_text(encoding="utf-8"))
    patients, table = load_patients(), patient_table_schema()
    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for model in models:
        results = run_model(model, cases, patients, table)
        summary = evaluate(results)
        output = EVAL_RESULTS_DIR / f"query_{split}_{model.replace(':', '_')}.json"
        payload = {"summary": summary, "cases": [asdict(r) for r in results]}
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n## {model} on {split} ({len(cases)} cases)")
        print(
            f"Accuracy {summary['accuracy']:.1%} | brief {summary['brief']} | "
            f"by complexity {summary['by_stratum']} | invalid specs {summary['invalid_specs']}"
        )
        print(f"Criteria: {summary['criteria']} -> {'PASS' if summary['passes'] else 'FAIL'}")
        for r in results:
            if not r.correct:
                print(f"  wrong: {r.id} ({r.reason})")
                print(f"    expected: {r.expected}\n    got:      {r.actual}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("models", nargs="*", default=[LLM_MODEL])
    args = parser.parse_args()
    main(args.split, args.models)
