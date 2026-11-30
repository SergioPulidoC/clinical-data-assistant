"""Turn a human-reviewed candidates file into a final eval set, optionally split into dev and test.

Usage:
    python -m clinical_data_assistant.evals.review [candidates.json] [output.json]
    python -m clinical_data_assistant.evals.review candidates.json --split NAME
        (writes NAME_dev.json and NAME_test.json)
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from clinical_data_assistant.config import EVALS_DIR, SEED

DEFAULT_CANDIDATES: Path = EVALS_DIR / "review" / "extraction_candidates.json"
DEFAULT_OUTPUT: Path = EVALS_DIR / "extraction_cases.json"
DECISIONS: frozenset[str] = frozenset({"keep", "discard"})
FINAL_FIELDS: tuple[str, ...] = ("id", "question", "expected", "source", "style")
OPTIONAL_FIELDS: tuple[str, ...] = ("stratum",)


class ReviewIncompleteError(ValueError):
    """Raised when a candidate has no keep/discard decision."""


def finalize(candidates: list[dict]) -> list[dict]:
    """Keep the cases marked "keep", without review bookkeeping fields.

    Raises:
        ReviewIncompleteError: If any candidate isn't marked "keep" or "discard".
    """
    undecided = [c["id"] for c in candidates if c.get("review") not in DECISIONS]
    if undecided:
        raise ReviewIncompleteError(f"Mark these as keep or discard first: {undecided}")
    fields = FINAL_FIELDS + tuple(f for f in OPTIONAL_FIELDS if any(c.get(f) for c in candidates))
    return [{k: c.get(k, "") for k in fields} for c in candidates if c["review"] == "keep"]


def split_dev_test(cases: list[dict], seed: int = SEED) -> tuple[list[dict], list[dict]]:
    """Half of each (stratum, style) group goes to test; the brief's questions always do.

    The stratum is the case's `stratum` field if set, otherwise its expected answer.

    Dev is for iterating on prompts; test is run once and reported.
    """
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    test = [case for case in cases if case["source"] == "brief"]
    for case in cases:
        if case["source"] != "brief":
            groups[(case.get("stratum") or str(case["expected"]), case["style"])].append(case)
    rng = random.Random(seed)
    dev = []
    for key in sorted(groups):
        group = groups[key]
        rng.shuffle(group)
        half = len(group) // 2
        test += group[:half]
        dev += group[half:]
    return dev, test


def _write(cases: list[dict], path: Path) -> None:
    path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(cases)} cases -> {path}")


def main(candidates_path: Path, output_path: Path, split_name: str | None) -> None:
    """Write the final eval set (or its dev/test halves)."""
    candidates = json.loads(candidates_path.read_text(encoding="utf-8"))
    final = finalize(candidates)
    print(f"Kept {len(final)} of {len(candidates)} candidates")
    if split_name:
        dev, test = split_dev_test(final)
        _write(dev, EVALS_DIR / f"{split_name}_dev.json")
        _write(test, EVALS_DIR / f"{split_name}_test.json")
    else:
        _write(final, output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("candidates", nargs="?", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--split", metavar="NAME", help="write NAME_dev.json and NAME_test.json")
    args = parser.parse_args()
    main(args.candidates, args.output, args.split)
