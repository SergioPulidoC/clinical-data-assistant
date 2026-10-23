"""Turn a human-reviewed candidates file into a final eval set.

Usage: python -m data_doctor.evals.review [candidates.json] [output.json]
"""

import argparse
import json
from pathlib import Path

from data_doctor.config import EVALS_DIR

DEFAULT_CANDIDATES: Path = EVALS_DIR / "review" / "extraction_candidates.json"
DEFAULT_OUTPUT: Path = EVALS_DIR / "extraction_cases.json"
DECISIONS: frozenset[str] = frozenset({"keep", "discard"})
FINAL_FIELDS: tuple[str, ...] = ("id", "question", "expected", "source", "style")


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
    return [{k: c[k] for k in FINAL_FIELDS} for c in candidates if c["review"] == "keep"]


def main(candidates_path: Path, output_path: Path) -> None:
    """Write the final eval set and report how many cases were kept."""
    candidates = json.loads(candidates_path.read_text(encoding="utf-8"))
    final = finalize(candidates)
    output_path.write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Kept {len(final)} of {len(candidates)} candidates -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("candidates", nargs="?", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    main(args.candidates, args.output)
