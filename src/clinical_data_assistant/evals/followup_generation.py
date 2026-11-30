"""Build follow-up eval cases from templates: code writes the follow-up and its true answer.

A case is a first question with a known answer (a reviewed query or extraction case) plus a
short follow-up. Follow-ups are formulaic ("same for men", "give me a graph"), so code writes
them from templates instead of an LLM, and computes the combined answer itself (not with the
merge code being evaluated). No review step: the expected answer follows from the template.

Usage: python -m clinical_data_assistant.evals.followup_generation [--round N]
"""

import argparse
import copy
import json
import random
from pathlib import Path

from clinical_data_assistant.agent.conversation import refers_back
from clinical_data_assistant.agent.prediction import requested_targets, stated_targets
from clinical_data_assistant.agent.query_planner import asks_for_chart
from clinical_data_assistant.config import EVALS_DIR, SEED
from clinical_data_assistant.evals.generation import round_path, round_rng_seed

CASES_PATH: Path = EVALS_DIR / "followup_cases.json"
CASES: dict[str, int] = {
    "repeat": 6,  # "same for men": the previous query, for other patients
    "those_filter": 4,  # "how many of those are smokers?": a new count about those patients
    "chart": 4,  # "give me a graph": the previous result as a chart
    "those_group": 3,  # "show them by sex": those patients counted per group
    "new_question": 3,  # a standalone question: nothing carried over
    "prediction": 4,  # "what if she were 60 years old?": the previous patient, one fact changed
}

# Filters a follow-up can add or swap, as the words a user would type.
FILTER_WORDS: dict[tuple[str, str | int], str] = {
    ("sex", "Female"): "women",
    ("sex", "Male"): "men",
    ("smoker", "Yes"): "smokers",
    ("smoker", "No"): "non-smokers",
    ("readmitted", 1): "readmitted patients",
    ("readmitted", 0): "patients who weren't readmitted",
    ("urban", 1): "urban patients",
    ("urban", 0): "rural patients",
    ("diet_quality", "Poor"): "patients with a poor diet",
    ("exercise_frequency", "None"): "patients who never exercise",
}
GROUP_WORDS: dict[str, str] = {
    "sex": "sex",
    "diet_quality": "diet quality",
    "exercise_frequency": "exercise frequency",
    "income_bracket": "income bracket",
    "education_level": "education level",
    "diagnosis_code": "diagnosis code",
}
REPEAT_TEMPLATES: tuple[str, ...] = ("same for {who}", "what about {who}?")
THOSE_FILTER_TEMPLATES: tuple[str, ...] = ("how many of those are {who}?", "and of those, {who}?")
CHART_TEMPLATES: tuple[str, ...] = ("give me a graph", "show it as a chart", "can you plot that?")
THOSE_GROUP_TEMPLATES: tuple[str, ...] = ("show them by {column}", "break those down by {column}")


def load_cases(*names: str) -> list[dict]:
    """Reviewed eval cases, used as first questions with known answers."""
    cases = []
    for name in names:
        cases += json.loads((EVALS_DIR / name).read_text(encoding="utf-8"))
    return cases


def repeat_case(first: dict, rng: random.Random) -> tuple[str, dict]:
    """ "Same for {who}": swap or add one filter; everything else stays as it was."""
    spec = first["expected"]
    column, value = rng.choice(_new_filters(spec))
    expected = copy.deepcopy(spec)
    expected["filters"] = [f for f in spec["filters"] if f["column"] != column]
    expected["filters"].append({"column": column, "op": "==", "value": value})
    who = FILTER_WORDS[(column, value)]
    return rng.choice(REPEAT_TEMPLATES).format(who=who), expected


def those_filter_case(first: dict, rng: random.Random) -> tuple[str, dict]:
    """ "How many of those are {who}?": the previous filters plus one, counted."""
    spec = first["expected"]
    column, value = rng.choice(_new_filters(spec, swap=False))
    filters = [*spec["filters"], {"column": column, "op": "==", "value": value}]
    who = FILTER_WORDS[(column, value)]
    message = rng.choice(THOSE_FILTER_TEMPLATES).format(who=who)
    return message, _count(filters)


def chart_case(first: dict, rng: random.Random) -> tuple[str, dict]:
    """ "Give me a graph": the previous query, drawn."""
    return rng.choice(CHART_TEMPLATES), first["expected"] | {"chart": True}


def those_group_case(first: dict, rng: random.Random) -> tuple[str, dict]:
    """ "Show them by {column}": the previous patients counted per group."""
    used = {f["column"] for f in first["expected"]["filters"]}
    column = rng.choice([c for c in GROUP_WORDS if c not in used])
    message = rng.choice(THOSE_GROUP_TEMPLATES).format(column=GROUP_WORDS[column])
    expected = _count(first["expected"]["filters"])
    expected["group_by"] = [{"column": column, "bins": []}]
    return message, expected


def prediction_case(first: dict, rng: random.Random) -> tuple[str, dict]:
    """ "What if she were 60 years old?": the previous patient's facts with one changed."""
    values = first["expected"]
    subject, possessive = {"Female": ("she", "her"), "Male": ("he", "his")}.get(
        values.get("sex", ""), ("the patient", "the patient's")
    )
    change = rng.choice(["age", "bmi"])
    if change == "age":
        new = rng.choice([a for a in range(25, 81, 5) if a != values.get("age")])
        message = f"what if {subject} were {new} years old?"
    else:
        new = round(rng.uniform(19, 38), 1)
        message = f"what if {possessive} BMI were {new}?"
    return message, values | {change: new}


def first_turn_pool(kind: str, query_cases: list[dict], extraction_cases: list[dict]) -> list[dict]:
    """The first questions each follow-up type can build on."""
    plain = [c for c in query_cases if not c["expected"]["chart"]]
    if kind == "repeat":
        return [c for c in plain if _new_filters(c["expected"])]
    if kind == "those_filter":
        return [c for c in plain if _new_filters(c["expected"], swap=False)]
    if kind == "chart":
        return [c for c in plain if c["expected"]["group_by"]]
    if kind == "those_group":
        return [c for c in plain if c["expected"]["metric"] == "count"]
    if kind == "new_question":
        return [c for c in plain if _standalone(c["question"])]
    return [
        c
        for c in extraction_cases
        if requested_targets(c["question"]) and not stated_targets(c["question"])
    ]


def generate_cases(round_: int = 1) -> list[dict]:
    """Every follow-up case, each with its first question and the combined true answer."""
    rng = random.Random(round_rng_seed(round_, SEED))
    query_cases = load_cases("query_dev.json", "query_test.json")
    extraction_cases = load_cases("extraction_cases.json")
    builders = {
        "repeat": repeat_case,
        "those_filter": those_filter_case,
        "chart": chart_case,
        "those_group": those_group_case,
        "prediction": prediction_case,
    }
    prefix = "" if round_ == 1 else f"r{round_}_"
    cases = []
    for kind, count in CASES.items():
        pool = first_turn_pool(kind, query_cases, extraction_cases)
        for n, first in enumerate(rng.sample(pool, count)):
            if kind == "new_question":
                # The "follow-up" is another reviewed question; the first one is the context.
                second = rng.choice([c for c in pool if c["id"] != first["id"]])
                message, expected = second["question"], second["expected"]
            else:
                message, expected = builders[kind](first, rng)
            cases.append(
                {
                    "id": f"{prefix}{kind}_{n:02d}",
                    "kind": kind,
                    "first_question": first["question"],
                    "first_expected": first["expected"],
                    "message": message,
                    "expected": expected,
                }
            )
    return cases


def _new_filters(spec: dict, swap: bool = True) -> list[tuple[str, str | int]]:
    """Filters a follow-up could swap in or add: not already applied, not a grouped column.

    Without `swap`, only columns the query doesn't filter yet: "of those smokers, how many
    are non-smokers?" makes no sense.
    """
    current = {(f["column"], f["value"]) for f in spec["filters"] if f["op"] == "=="}
    filtered = {f["column"] for f in spec["filters"]}
    grouped = {g["column"] for g in spec["group_by"]}
    return [
        (column, value)
        for column, value in FILTER_WORDS
        if (column, value) not in current
        and column not in grouped
        and (swap or column not in filtered)
    ]


def _count(filters: list[dict]) -> dict:
    return {
        "metric": "count",
        "filters": list(filters),
        "group_by": [],
        "targets": [],
        "chart": False,
    }


def _standalone(question: str) -> bool:
    """A question that reads as new: no word pointing back and no chart request."""
    return not refers_back(question) and not asks_for_chart(question)


def main(round_: int) -> None:
    """Write the cases (no review step: the answers follow from the templates)."""
    cases = generate_cases(round_)
    path = round_path(CASES_PATH, round_)
    path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    for case in cases:
        print(f"{case['id']}: {case['first_question']}\n    -> {case['message']}")
    print(f"Wrote {len(cases)} cases to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--round", type=int, default=1, help="2+ builds a fresh set")
    main(parser.parse_args().round)
