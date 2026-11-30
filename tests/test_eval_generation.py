import random

import pytest

from clinical_data_assistant.data.schema import FEATURES
from clinical_data_assistant.evals import generation
from clinical_data_assistant.evals.extraction_generation import (
    FACT_TEXT,
    HELD_OUT_PHRASES,
    TRAPS,
    build_plan,
    describe_fact,
    sample_value,
    validate_question,
)
from clinical_data_assistant.evals.generation import held_out_violations
from clinical_data_assistant.evals.review import ReviewIncompleteError, finalize, split_dev_test
from clinical_data_assistant.llm.base import ChatResponse


def test_held_out_phrases_come_from_the_prompt_guide():
    assert "athlete" in HELD_OUT_PHRASES
    assert "doesn't exercise" in HELD_OUT_PHRASES
    assert "smoker" not in HELD_OUT_PHRASES  # plain words stay allowed


def test_held_out_check_matches_whole_phrases_only():
    phrases = ["rural", "low-income"]

    assert held_out_violations("Lives in a RURAL area", phrases) == ["uses prompt wording 'rural'"]
    assert held_out_violations("A ruralist with a low income", phrases) == []


def test_numbers_must_appear_as_digits():
    facts = {"age": 41, "bmi": 27.5, "sex": "Male"}

    assert validate_question("A 41 yo man, BMI 27.5", facts) == []
    assert validate_question("A forty-one yo man, BMI 27.5", facts) == [
        "number 41 for age is missing"
    ]


def test_every_feature_value_has_a_description():
    rng = random.Random(0)
    for feature in FEATURES:
        for _ in range(20):
            assert describe_fact(feature, sample_value(rng, feature))
    assert set(FACT_TEXT) == set(FEATURES)


def test_plan_is_reproducible_and_traps_exclude_the_hinted_feature():
    plan = build_plan(random.Random(0))

    assert plan == build_plan(random.Random(0))
    assert len(plan) == 40
    for _, _, trap, facts in plan:
        if trap:
            assert TRAPS[trap][0] not in facts


def candidate(case_id: str, review: str) -> dict:
    return {
        "id": case_id, "question": "q", "expected": {}, "source": "generated",
        "style": "typical", "review": review, "auto_check_problems": [],
    }  # fmt: skip


def test_finalize_keeps_only_kept_cases_without_review_fields():
    final = finalize([candidate("a", "keep"), candidate("b", "discard")])

    assert final == [
        {"id": "a", "question": "q", "expected": {}, "source": "generated", "style": "typical"}
    ]


def test_finalize_refuses_undecided_cases():
    with pytest.raises(ReviewIncompleteError, match="b"):
        finalize([candidate("a", "keep"), candidate("b", "pending")])


def test_held_out_check_sees_through_unusual_hyphens():
    assert held_out_violations("a low\u2011income pt", ["low-income"]) == [
        "uses prompt wording 'low-income'"
    ]


def test_split_keeps_brief_in_test_and_halves_each_group():
    cases = [{"id": "b", "expected": "table", "source": "brief", "style": "brief"}]
    cases += [
        {"id": f"{r}{i}", "expected": r, "source": "generated", "style": "typical"}
        for r in ("table", "documents")
        for i in range(4)
    ]

    dev, test = split_dev_test(cases)

    assert "b" in {c["id"] for c in test}
    assert len(dev) == 4 and len(test) == 5
    assert sum(c["expected"] == "table" for c in dev) == 2
    assert split_dev_test(cases) == (dev, test)


def test_malformed_generator_replies_are_retried(monkeypatch):
    replies = iter(['{"question": "cut off', '{"question": "How many smokers?"}'])

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def chat(self, *args, **kwargs):
            return ChatResponse(content=next(replies))

    monkeypatch.setattr(generation, "OllamaClient", FakeClient)

    question, problems = generation.generate_question("sys", "prompt", 0, validate=lambda q: [])

    assert (question, problems) == ("How many smokers?", [])


def test_fresh_rounds_get_their_own_file_and_seed(tmp_path):
    path = tmp_path / "grader_candidates.json"

    assert generation.round_path(path, 1) == path  # round 1 replays the original set
    assert generation.round_path(path, 2) == tmp_path / "grader_candidates_r2.json"
    assert generation.round_rng_seed(1, 0) == 0
    assert generation.round_rng_seed(2, 0) != generation.round_rng_seed(1, 0)
