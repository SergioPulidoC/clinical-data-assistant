"""Measure the relevance grader on real search results, against truth computed from diagnosis codes.

Usage: python -m clinical_data_assistant.evals.grader_eval {dev,test}
Iterate on dev; run test once and report it.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from clinical_data_assistant.agent.grader import grade
from clinical_data_assistant.agent.notes_answer import CANDIDATES
from clinical_data_assistant.config import EMBEDDING_MODEL, EVAL_RESULTS_DIR, EVALS_DIR, LLM_MODEL
from clinical_data_assistant.documents.collection import NoteCollection, load_collection
from clinical_data_assistant.evals.grader_truth import condition_notes, truth_chunks
from clinical_data_assistant.llm.base import Embedder, LLMClient
from clinical_data_assistant.llm.ollama_client import OllamaClient, OllamaEmbedder

# Acceptance criteria, fixed before seeing any results (see the plan).
MIN_PRECISION: float = 0.85
MIN_RECALL: float = 0.80
MIN_NONE_CORRECT: float = 0.90


@dataclass(frozen=True)
class GraderCaseResult:
    """How the grader did on one case.

    Attributes:
        precision: Share of kept chunks that come from the right notes (None if nothing kept).
        recall: Share of the truth chunks among the candidates that were kept (None if no
            truth chunk was retrieved, which is a retrieval miss, not a grader error).
    """

    id: str
    source: str
    kind: str
    kept: list[str]
    truth_in_candidates: list[str]
    precision: float | None
    recall: float | None
    correct: bool


def score_case(
    case: dict, kept: list[str], candidates: list[str], collection: NoteCollection
) -> GraderCaseResult:
    """Score one grading against the truth."""
    expected = case["expected"]
    truth = truth_chunks(collection, expected)
    truth_seen = [c for c in candidates if c in truth]
    if expected["kind"] == "none":
        return GraderCaseResult(
            case["id"], case["source"], "none", kept, [], None, None, correct=not kept
        )
    right_notes = condition_notes(collection, expected["codes"])
    from_right_notes = [c for c in kept if c.split("#", 1)[0] in right_notes]
    precision = len(from_right_notes) / len(kept) if kept else None
    recall = len([c for c in truth_seen if c in kept]) / len(truth_seen) if truth_seen else None
    correct = (precision == 1.0 or precision is None and not truth_seen) and recall in (1.0, None)
    return GraderCaseResult(
        case["id"], case["source"], "section", kept, truth_seen, precision, recall, correct
    )


def run(
    client: LLMClient, embedder: Embedder, collection: NoteCollection, cases: Sequence[dict]
) -> list[GraderCaseResult]:
    """Search and grade every case the way the assistant does."""
    results = []
    for case in cases:
        hits = collection.index.search(case["question"], embedder, k=CANDIDATES)
        grading = grade(client, case["question"], hits)
        kept = [h.chunk.chunk_id for h in grading.relevant]
        candidates = [h.chunk.chunk_id for h in hits]
        results.append(score_case(case, kept, candidates, collection))
    return results


def evaluate(results: Sequence[GraderCaseResult]) -> dict:
    """Averages over the generated cases, the brief anchors, and whether the criteria pass."""
    generated = [r for r in results if r.source != "brief"]
    sections = [r for r in generated if r.kind == "section"]
    precisions = [r.precision for r in sections if r.precision is not None]
    recalls = [r.recall for r in sections if r.recall is not None]
    nones = [r for r in generated if r.kind == "none"]
    brief = [r for r in results if r.source == "brief"]
    precision = sum(precisions) / len(precisions) if precisions else None
    recall = sum(recalls) / len(recalls) if recalls else None
    none_correct = sum(r.correct for r in nones) / len(nones) if nones else None
    criteria = {
        "brief_all_correct": all(r.correct for r in brief) if brief else None,
        f"precision_at_least_{MIN_PRECISION}": precision is not None and precision >= MIN_PRECISION,
        f"recall_at_least_{MIN_RECALL}": recall is not None and recall >= MIN_RECALL,
        f"none_correct_at_least_{MIN_NONE_CORRECT:.0%}": (
            none_correct is not None and none_correct >= MIN_NONE_CORRECT
        ),
    }
    return {
        "precision": precision,
        "recall": recall,
        "none_correct": none_correct,
        "retrieval_misses": sum(r.recall is None for r in sections),
        "brief": f"{sum(r.correct for r in brief)}/{len(brief)}",
        "criteria": criteria,
        "passes": all(v for v in criteria.values() if v is not None),
    }


def main(split: str) -> None:
    """Evaluate the grader on the dev or test set and print the results."""
    sys.stdout.reconfigure(encoding="utf-8")
    cases = json.loads((EVALS_DIR / f"grader_{split}.json").read_text(encoding="utf-8"))
    embedder = OllamaEmbedder(EMBEDDING_MODEL)
    collection = load_collection(embedder)
    results = run(OllamaClient(LLM_MODEL), embedder, collection, cases)
    summary = evaluate(results)
    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "cases": [asdict(r) for r in results]}
    (EVAL_RESULTS_DIR / f"grader_{split}.json").write_text(json.dumps(payload, indent=2))
    print(f"## grader on {split} ({len(cases)} cases)")
    print({k: v for k, v in summary.items() if k != "criteria"})
    print(f"Criteria: {summary['criteria']} -> {'PASS' if summary['passes'] else 'FAIL'}")
    for r in results:
        if not r.correct:
            print(f"  wrong: {r.id} precision={r.precision} recall={r.recall}")
            print(f"    kept:  {r.kept}\n    truth: {r.truth_in_candidates}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("split", choices=["dev", "test"])
    main(parser.parse_args().split)
