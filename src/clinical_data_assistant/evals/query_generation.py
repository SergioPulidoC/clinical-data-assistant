"""Build candidate table-query cases from random query specs, for human review.

Code samples a spec, pandas computes its answer, and the generator only phrases the question.

Usage: python -m clinical_data_assistant.evals.query_generation [--only STRATUM]
--only appends just that stratum to the existing candidates file, keeping earlier reviews.
Then review evals/review/query_candidates.json and run
python -m clinical_data_assistant.evals.review evals/review/query_candidates.json --split query
"""

import argparse
import json
import random
import re
import sys
from dataclasses import asdict
from pathlib import Path

from clinical_data_assistant.agent.query_planner import system_prompt
from clinical_data_assistant.config import EVALS_DIR, SEED
from clinical_data_assistant.data.loader import load_patients
from clinical_data_assistant.evals.generation import (
    QUOTED_PHRASE,
    STYLES,
    Candidate,
    generate_question,
    held_out_violations,
    round_path,
    round_rng_seed,
    write_candidates,
)
from clinical_data_assistant.tools.query_engine import run_query
from clinical_data_assistant.tools.query_spec import Filter, Grouping, QuerySpec
from clinical_data_assistant.tools.table_schema import Column, TableSchema, patient_table_schema

CANDIDATES_PATH: Path = EVALS_DIR / "review" / "query_candidates.json"
CASES: dict[str, dict[str, int]] = {  # complexity -> cases per style
    "simple": {"typical": 6, "clinician": 4},
    "medium": {"typical": 8, "clinician": 6},
    "complex": {"typical": 6, "clinician": 4},
    "chart": {"typical": 5, "clinician": 3},
}
# A smaller set for fresh test rounds (about 20 cases).
FRESH_CASES: dict[str, dict[str, int]] = {
    "simple": {"typical": 3, "clinician": 2},
    "medium": {"typical": 4, "clinician": 3},
    "complex": {"typical": 3, "clinician": 2},
    "chart": {"typical": 2, "clinician": 1},
}

# Realistic thresholds per numeric column, and how many decimals to round them to.
THRESHOLDS: dict[str, tuple[float, float, int]] = {
    "age": (25, 80, 0),
    "bmi": (20, 35, 1),
    "medication_count": (1, 8, 0),
    "days_hospitalized": (2, 12, 0),
    "last_lab_glucose": (80, 160, 0),
    "albumin_globulin_ratio": (0.2, 0.8, 2),
    "alanine_aminotransferase": (20, 35, 1),
}

# How each column and value reads in a question.
COLUMN_WORDS: dict[str, str] = {
    "age": "age",
    "sex": "sex",
    "bmi": "BMI",
    "smoker": "smoking status",
    "diagnosis_code": "diagnosis code",
    "medication_count": "number of medications",
    "days_hospitalized": "days in hospital",
    "readmitted": "readmission",
    "last_lab_glucose": "latest glucose",
    "exercise_frequency": "exercise frequency",
    "diet_quality": "diet quality",
    "income_bracket": "income bracket",
    "education_level": "education level",
    "urban": "city or non-city residence",
    "albumin_globulin_ratio": "albumin/globulin ratio",
    "chronic_obstructive_pulmonary_disease": "COPD class",
    "alanine_aminotransferase": "ALT",
}
VALUE_WORDS: dict[str, dict[object, str]] = {
    "sex": {"Male": "who are male", "Female": "who are female"},
    "smoker": {"Yes": "who smoke", "No": "who don't smoke"},
    "readmitted": {1: "who were readmitted", 0: "who were not readmitted"},
    "urban": {1: "who live in a city", 0: "who don't live in a city"},
    "exercise_frequency": {"None": "who never exercise"},
    "education_level": {"None": "with no formal education"},
}
OP_WORDS: dict[str, str] = {">": "above", ">=": "at least", "<": "below", "<=": "at most"}

SYSTEM_PROMPT = (
    "You write realistic questions that clinical analysts ask about a hospital's patient data. "
    "Each is one short question. Reply with the question only, with no notes about it."
)
PROMPT_TEMPLATE = """Write one question asking for exactly this, no more and no less:
{request}
Ask it the way an analyst would, in your own words; don't copy the wording above.
Make the logic unambiguous: it must be clear which conditions apply together.
Keep every number exactly as given, written as digits.{range_rule}
{style}"""
# Only added when the query has ranges, so its example number can't leak into other questions.
RANGE_RULE = """
Each "split at" number starts a new range: a split at 38 means one range below 38 and the next
from 38. If you write ranges, their boundaries must match that exactly."""

# The brief's table questions and the spec each one means: the gold anchor.
BRIEF_QUESTIONS: dict[str, tuple[str, QuerySpec]] = {
    "brief_smokers": (
        "How many smokers are in the dataset?",
        QuerySpec("count", filters=(Filter("smoker", "==", "Yes"),)),
    ),
    "brief_males_readmitted": (
        "How many males older than 40 are readmitted?",
        QuerySpec(
            "count",
            filters=(
                Filter("sex", "==", "Male"),
                Filter("age", ">", 40),
                Filter("readmitted", "==", 1),
            ),
        ),
    ),
    "brief_five_medications": (
        "How many patients were taking more than 5 medications?",
        QuerySpec("count", filters=(Filter("medication_count", ">", 5),)),
    ),
    "brief_lab_comparison": (
        "Compare lab results across readmitted vs non-readmitted patients.",
        QuerySpec(
            "mean",
            group_by=(Grouping("readmitted"),),
            targets=("last_lab_glucose", "albumin_globulin_ratio", "alanine_aminotransferase"),
        ),
    ),
}

HELD_OUT_PHRASES: tuple[str, ...] = tuple(
    QUOTED_PHRASE.findall(system_prompt(patient_table_schema()))
)


def sample_threshold(rng: random.Random, column: str) -> float:
    """A realistic threshold for a numeric column."""
    low, high, decimals = THRESHOLDS[column]
    value = round(rng.uniform(low, high), decimals)
    return int(value) if decimals == 0 else value


def sample_filter(rng: random.Random, column: Column) -> Filter:
    """One random condition on a column."""
    if column.kind == "numeric":
        return Filter(column.name, rng.choice(list(OP_WORDS)), sample_threshold(rng, column.name))
    if len(column.values) > 2 and rng.random() < 0.25:
        return Filter(column.name, "in", tuple(rng.sample(column.values, 2)))
    return Filter(column.name, "==", rng.choice(column.values))


def sample_spec(rng: random.Random, table: TableSchema, complexity: str) -> QuerySpec:
    """A random query; complexity sets the filters, grouping and whether a chart is asked for."""
    numeric = [c for c in table.columns if c.name in THRESHOLDS]
    # These two draws happen for every complexity, in this order, so that adding a stratum
    # never changes the specs already generated (and reviewed) for the others.
    medium_grouped = rng.random() < 0.5
    complex_filters = rng.randint(2, 3)
    n_filters, grouped = {"simple": (1, False), "medium": (2, medium_grouped)}.get(
        complexity, (complex_filters, True)
    )
    if complexity == "chart":
        n_filters = rng.randint(1, 2)
    filter_columns = rng.sample(list(table.columns), n_filters)
    filters = tuple(sample_filter(rng, c) for c in filter_columns)
    group_by: tuple[Grouping, ...] = ()
    if grouped:
        free = [c for c in table.columns if c not in filter_columns]
        column = rng.choice(free)
        bins: tuple[float, ...] = ()
        if column.kind == "numeric":
            column = rng.choice([c for c in numeric if c in free])
            bins = tuple(sorted({sample_threshold(rng, column.name) for _ in range(2)}))
        group_by = (Grouping(column.name, bins),)
    metric = rng.choice(
        ["count", "share", "mean"] if complexity != "simple" else ["count", "share"]
    )
    targets: tuple[str, ...] = ()
    if metric == "mean":
        used = {g.column for g in group_by}
        targets = (rng.choice([c.name for c in numeric if c.name not in used]),)
    return QuerySpec(
        metric, filters=filters, group_by=group_by, targets=targets, chart=complexity == "chart"
    )


def describe_request(spec: QuerySpec) -> str:
    """The spec in plain words, for the generator."""
    conditions = " and ".join(_condition_words(f) for f in spec.filters)
    patients = f"patients {conditions}" if conditions else "all patients"
    if spec.metric == "count":
        request = f"how many {patients} there are"
    elif spec.metric == "share":
        request = (
            f"how {patients} split, as percentages"
            if spec.group_by
            else f"what percentage of all patients are patients {conditions}"
        )
    else:
        request = f"the {spec.metric} {COLUMN_WORDS[spec.targets[0]]} of {patients}"
    for grouping in spec.group_by:
        words = COLUMN_WORDS[grouping.column]
        if grouping.bins:
            cuts = " and ".join(_number(b) for b in grouping.bins)
            request += f", broken down by {words} ranges split at {cuts}"
        else:
            request += f", broken down by {words}"
    if spec.chart:
        request += ", shown as a chart"
    return request


def _condition_words(flt: Filter) -> str:
    words = COLUMN_WORDS[flt.column]
    if flt.op in OP_WORDS:
        return f"with {words} {OP_WORDS[flt.op]} {_number(flt.value)}"
    values = flt.value if flt.op == "in" else (flt.value,)
    named = [VALUE_WORDS.get(flt.column, {}).get(v, f"with {words} {v}") for v in values]
    return " or ".join(named) if flt.op == "in" else named[0]


def _number(value: object) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def spec_to_dict(spec: QuerySpec) -> dict:
    """The spec in the same JSON shape the planner produces."""
    data = asdict(spec)
    data["filters"] = list(data["filters"])
    for flt in data["filters"]:
        if isinstance(flt["value"], tuple):
            flt["value"] = list(flt["value"])
    data["group_by"] = list(data["group_by"])
    for grouping in data["group_by"]:
        grouping["bins"] = list(grouping["bins"])
    data["targets"] = list(data["targets"])
    return data


def validate_question(question: str, spec: QuerySpec) -> list[str]:
    """Automatic checks: no held-out wording, and every threshold appears as digits."""
    problems = held_out_violations(question, HELD_OUT_PHRASES)
    numbers = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", question)}
    expected = [f.value for f in spec.filters if f.op in OP_WORDS]
    expected += [b for g in spec.group_by for b in g.bins]
    problems += [f"number {_number(v)} is missing" for v in expected if float(v) not in numbers]
    return problems


def candidates_path(round_: int) -> Path:
    """Where this round's candidates are written."""
    return round_path(CANDIDATES_PATH, round_)


def generate_candidates(only: str | None = None, round_: int = 1) -> list[Candidate]:
    """Brief anchors first, then generated cases (each with at least one matching patient).

    With `only`, every stratum's specs are still sampled (so random draws match a full run),
    but just that stratum's questions are generated and returned, without the brief anchors.
    Later rounds use a different seed and size (FRESH_CASES), for a fresh test set.
    """
    rng = random.Random(round_rng_seed(round_, SEED))
    table, patients = patient_table_schema(), load_patients()
    candidates = [] if only else brief_anchors()
    n = -1
    prefix = "" if round_ == 1 else f"r{round_}_"
    for complexity, per_style in (CASES if round_ == 1 else FRESH_CASES).items():
        for style, count in per_style.items():
            for i in range(count):
                n += 1
                spec = sample_spec(rng, table, complexity)
                while run_query(patients, spec, table).matched == 0:
                    spec = sample_spec(rng, table, complexity)
                if only and complexity != only:
                    continue
                has_ranges = any(g.bins for g in spec.group_by)
                prompt = PROMPT_TEMPLATE.format(
                    request=describe_request(spec),
                    range_rule=RANGE_RULE if has_ranges else "",
                    style=STYLES[style],
                )
                question, problems = generate_question(
                    SYSTEM_PROMPT,
                    prompt,
                    seed=SEED + n + 10_000 * (round_ - 1),
                    validate=lambda q, s=spec: validate_question(q, s),
                )
                case_id = f"{prefix}{complexity}_{style}_{i:02d}"
                candidates.append(
                    Candidate(
                        case_id,
                        question,
                        spec_to_dict(spec),
                        "generated",
                        style,
                        "pending",
                        problems,
                        complexity,
                    )  # fmt: skip
                )
                print(f"{case_id}: {question}\n    = {describe_request(spec)}")
    return candidates


def brief_anchors() -> list[Candidate]:
    """The brief's table questions, pre-approved since they are the gold anchors."""
    return [
        Candidate(case_id, question, spec_to_dict(spec), "brief", "brief", "keep", [], "brief")
        for case_id, (question, spec) in BRIEF_QUESTIONS.items()
    ]


def main(only: str | None, round_: int) -> None:
    """Generate the candidates (or append one stratum) and write them for review."""
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console defaults to cp1252
    path = candidates_path(round_)
    new = generate_candidates(only, round_)
    if not only:
        write_candidates(new, path)
        return
    existing = [Candidate(**c) for c in json.loads(path.read_text(encoding="utf-8"))]
    clashes = {c.id for c in existing} & {c.id for c in new}
    if clashes:
        raise ValueError(f"Candidates already exist: {sorted(clashes)}")
    write_candidates(existing + new, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=list(CASES), help="append just this stratum")
    parser.add_argument("--round", type=int, default=1, help="2+ builds a fresh test set")
    args = parser.parse_args()
    main(args.only, args.round)
