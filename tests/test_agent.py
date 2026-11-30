import json
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from clinical_data_assistant.agent.agent import (
    CLARIFICATION_SOURCE,
    QUERY_FAILED,
    UNRESOLVED_FOLLOW_UP,
    Agent,
    AgentAnswer,
)
from clinical_data_assistant.agent.answer_writer import (
    fallback_table_answer,
    unsupported_numbers,
    write_table_answer,
)
from clinical_data_assistant.agent.conversation import (
    refers_back,
    standalone_question,
    table_follow_up,
    user_words,
)
from clinical_data_assistant.agent.evidence import check_evidence
from clinical_data_assistant.agent.extraction import Extraction
from clinical_data_assistant.agent.prediction import (
    CLARIFY_TARGET,
    answer_prediction,
    circular_reply,
    format_prediction,
    merge_extractions,
    requested_targets,
    stated_targets,
)
from clinical_data_assistant.agent.router import Route
from clinical_data_assistant.data.coercion import coerce_to_schema
from clinical_data_assistant.data.schema import ALT_TARGET, COPD_TARGET
from clinical_data_assistant.documents.collection import NoteCollection
from clinical_data_assistant.documents.index import VectorIndex
from clinical_data_assistant.llm.base import ChatResponse, Embedder, JsonSchema, LLMClient, Message
from clinical_data_assistant.models.predictor import Prediction
from clinical_data_assistant.tools.query_engine import QueryResult
from clinical_data_assistant.tools.query_spec import Filter, Grouping, QuerySpec, merge_follow_up
from clinical_data_assistant.tools.table_schema import patient_table_schema


class ScriptedLLM(LLMClient):
    """Replies with the given contents in order; fails the test if asked once too often."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls = 0

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[JsonSchema] | None = None,
        response_schema: JsonSchema | None = None,
    ) -> ChatResponse:
        self.calls += 1
        assert self.replies, "the LLM was called more times than scripted"
        return ChatResponse(content=self.replies.pop(0))


def route(name: str) -> str:
    return json.dumps({"route": name})


def query_result(table: pd.DataFrame, matched: int = 2961, description: str = "") -> QueryResult:
    return QueryResult(
        table=table, matched=matched, total=10000, description=description, chart=False
    )


# --- answer writer ---------------------------------------------------------------------------


def test_numbers_from_the_result_description_and_percentages_are_supported():
    result = query_result(
        pd.DataFrame({"share": [0.2961]}), description="Patients where age > 40 (2,961 of 10,000)"
    )

    assert unsupported_numbers("29.6% of the 10,000 patients over 40 smoke", result) == []


def test_invented_numbers_are_caught():
    result = query_result(pd.DataFrame({"count": [2961]}))

    assert unsupported_numbers("There are 3,100 smokers", result) == [3100.0]


def test_an_invented_number_falls_back_to_a_code_written_answer():
    result = query_result(pd.DataFrame({"count": [2961]}))
    llm = ScriptedLLM("There are about 3,000 smokers.")

    assert write_table_answer(llm, result) == "The count is 2,961."


def test_fallback_formats_shares_as_percentages():
    assert fallback_table_answer(query_result(pd.DataFrame({"share": [0.2961]}))) == (
        "The share is 29.6%."
    )


# --- conversation ----------------------------------------------------------------------------


def test_without_history_the_message_is_used_as_is_and_no_llm_call_is_made():
    llm = ScriptedLLM()

    assert standalone_question(llm, [], "How many smokers?") == "How many smokers?"
    assert llm.calls == 0


def test_a_broken_rewrite_falls_back_to_the_original_message():
    history = [{"role": "user", "content": "How many smokers?"}]

    assert standalone_question(ScriptedLLM("oops"), history, "and women?") == "and women?"


def test_evidence_text_is_everything_the_user_typed():
    history = [
        {"role": "user", "content": "A 55 year old man"},
        {"role": "assistant", "content": "Noted."},
    ]

    assert user_words(history, "predict ALT, BMI 31") == "A 55 year old man\npredict ALT, BMI 31"


# --- prediction ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "targets"),
    [
        ("Predict COPD for a smoker", [COPD_TARGET]),
        ("expected alanine_aminotransferases for a woman", [ALT_TARGET]),
        ("COPD class and ALT level for pt 52yo", [COPD_TARGET, ALT_TARGET]),
        ("Predict something for a 50 year old", []),
        ("Is this patient's salt intake high?", []),  # "alt" must be a whole word
    ],
)
def test_targets_are_detected_from_the_words(question, targets):
    assert requested_targets(question) == targets


def test_no_target_asks_which_one_without_calling_the_llm():
    llm = ScriptedLLM()

    answer = answer_prediction(llm, predictor=None, question="Predict for a 50 year old")

    assert answer.text == CLARIFY_TARGET
    assert llm.calls == 0


def test_prediction_answer_is_written_by_code_with_every_assumption():
    prediction = Prediction(
        target=ALT_TARGET,
        value=26.9,
        probabilities=None,
        used_inputs={},
        assumed={"bmi": 26.9},
        ignored={"age": 44, "sex": "Female"},
        out_of_range={},
    )
    extraction = Extraction(values={"age": 44}, evidence={"age": "44 years"}, rejected={})

    text = format_prediction(prediction, extraction)

    assert text.startswith("Predicted ALT: 26.90.")
    assert "Assumed (typical values, since you didn't give them): bmi = 26.9." in text
    assert "Not used by this model, so they don't change the result: age, sex." in text
    assert "almost entirely determined by BMI" in text


def test_copd_headline_ranks_the_classes():
    prediction = Prediction(
        target=COPD_TARGET,
        value=None,
        probabilities={"A": 0.4, "B": 0.3, "C": 0.07, "D": 0.23},
        used_inputs={"age": 55},
        assumed={},
        ignored={},
        out_of_range={},
    )
    extraction = Extraction(values={"age": 55}, evidence={"age": "55 year old"}, rejected={})

    text = format_prediction(prediction, extraction)

    assert (
        text.splitlines()[0] == "Predicted COPD class: most likely A (A 40%, B 30%, D 23%, C 7%)."
    )
    assert "age = 55 (from '55 year old')" in text


# --- the agent -------------------------------------------------------------------------------


@pytest.fixture
def patients() -> pd.DataFrame:
    rows = [{"smoker": "Yes", "age": 70}, {"smoker": "No", "age": 30}, {"smoker": "Yes", "age": 50}]
    return coerce_to_schema(pd.DataFrame(rows))


class NoSearchEmbedder(Embedder):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise AssertionError("these tests never search the notes")


NO_NOTES = NoteCollection({}, [], VectorIndex([], np.zeros((0, 1)), "fake"))


def agent(llm: LLMClient, patients: pd.DataFrame) -> Agent:
    return Agent(llm, None, patients, patient_table_schema(), NO_NOTES, NoSearchEmbedder())


def test_table_questions_are_computed_by_code_and_labelled(patients):
    spec = {
        "conditions": ["smokers"],
        "filters": [{"column": "smoker", "op": "==", "value": "Yes"}],
        "group_by": [],
        "metric": "count",
        "targets": [],
    }
    llm = ScriptedLLM(route("table"), json.dumps(spec), "There are 2 smokers.")

    answer = agent(llm, patients).answer("How many smokers?")

    assert answer.route is Route.TABLE
    assert answer.text == "There are 2 smokers."
    assert answer.query.table["count"].item() == 2
    assert "Patients where smoker == Yes (2 of 3); count." in answer.source


def test_an_unusable_query_gets_a_rephrase_request(patients):
    llm = ScriptedLLM(route("table"), "not a spec")

    answer = agent(llm, patients).answer("How many?")

    assert answer.text == QUERY_FAILED


def test_the_rewrite_never_sees_the_assistants_answers():
    class Recorder(ScriptedLLM):
        def chat(self, messages, tools=None, response_schema=None):
            self.seen = messages[-1]["content"]
            return super().chat(messages, tools, response_schema)

    history = [
        {"role": "user", "content": "How many smokers over 60?"},
        {"role": "assistant", "content": "There are 1,213."},
    ]
    llm = Recorder(json.dumps({"question": "How many smokers over 60 were readmitted?"}))

    standalone_question(llm, history, "and of those, readmitted?")

    assert "How many smokers over 60?" in llm.seen
    assert "1,213" not in llm.seen


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("And how many of those were readmitted?", True),
        ("what about women?", True),
        ("what if her bmi were 31?", True),
        ("Show them by diet quality as a chart", True),
        ("Ok, so can you predict ALT for a 18yo woman with a bmi of 20.4?", False),
        ("Predict COPD for a 52 yo smkr, 3 meds", False),
    ],
)
def test_only_messages_that_refer_back_are_rewritten(message, expected):
    assert refers_back(message) is expected


def test_standalone_messages_keep_the_users_exact_words_without_an_llm_call():
    llm = ScriptedLLM()
    history = [{"role": "user", "content": "How many smokers?"}]
    message = "Predict ALT for a 18yo woman with a bmi of 20.4"

    assert standalone_question(llm, history, message) == message
    assert llm.calls == 0


# --- follow-ups merged by code ---------------------------------------------------------------


def test_a_follow_up_keeps_the_previous_filters_and_replaces_same_column_ones():
    previous = QuerySpec(
        "count", filters=(Filter("chronic_obstructive_pulmonary_disease", "==", "D"),
                          Filter("sex", "==", "Female"))
    )  # fmt: skip
    follow_up = QuerySpec("count", filters=(Filter("sex", "==", "Male"),))

    merged = merge_follow_up(previous, follow_up)

    assert merged.filters == (
        Filter("chronic_obstructive_pulmonary_disease", "==", "D"),
        Filter("sex", "==", "Male"),
    )


def test_the_follow_up_decides_what_to_compute_about_those_patients():
    previous = QuerySpec("count", filters=(Filter("smoker", "==", "Yes"),))
    follow_up = QuerySpec("count", group_by=(Grouping("diet_quality"),), chart=True)

    merged = merge_follow_up(previous, follow_up)

    assert merged.group_by == (Grouping("diet_quality"),)
    assert merged.chart is True
    assert merged.filters == (Filter("smoker", "==", "Yes"),)


def test_new_patient_facts_override_the_previous_ones():
    previous = Extraction(
        values={"age": 44, "bmi": 27.1}, evidence={"age": "44yo", "bmi": "bmi 27.1"}, rejected={}
    )
    new = Extraction(values={"bmi": 31}, evidence={"bmi": "were 31"}, rejected={"age": "x"})

    merged = merge_extractions(previous, new)

    assert merged.values == {"age": 44, "bmi": 31}
    assert merged.evidence["bmi"] == "were 31"
    assert merged.rejected == {}  # age is known from before, so it isn't "not given"


def test_a_table_follow_up_is_planned_alone_and_merged_without_routing(patients):
    first = json.dumps(
        {"conditions": [], "filters": [{"column": "smoker", "op": "==", "value": "Yes"}],
         "group_by": [], "metric": "count", "targets": []}
    )  # fmt: skip
    follow = json.dumps(
        {"conditions": [], "filters": [{"column": "age", "op": ">", "value": 60}],
         "group_by": [], "metric": "count", "targets": []}
    )  # fmt: skip
    llm = ScriptedLLM(route("table"), first, "There are 2.", follow, "1 of them is over 60.")
    assistant = agent(llm, patients)

    previous = assistant.answer("How many smokers?")
    answer = assistant.answer("how many of those are over 60?", previous=previous)

    assert "smoker == Yes and age > 60 (1 of 3)" in answer.source
    assert "about the previous patients: smoker == Yes" in answer.question
    assert llm.calls == 5  # no router call and no rewrite for the follow-up


def test_a_follow_up_without_a_previous_answer_that_cant_be_resolved_asks_the_user(patients):
    history = [{"role": "user", "content": "How many smokers?"}]
    unchanged = json.dumps({"question": "how many of those are women?"})
    llm = ScriptedLLM(unchanged, unchanged)

    answer = agent(llm, patients).answer("how many of those are women?", history)

    assert answer.text == UNRESOLVED_FOLLOW_UP
    assert answer.source == CLARIFICATION_SOURCE


@pytest.mark.parametrize(
    ("question", "stated"),
    [
        ("Predict CODP for a patient with a COPD B", {COPD_TARGET: "COPD B"}),
        ("predict ALT for a pt with COPD class c", {COPD_TARGET: "COPD class c"}),
        ("predict COPD for a man whose ALT is 31.5", {ALT_TARGET: "ALT is 31.5"}),
        ("Predict COPD and ALT for a 55 year old", {}),
        ("predict COPD for a patient", {}),
    ],
)
def test_stated_target_values_are_found(question, stated):
    assert stated_targets(question) == stated


def test_a_question_giving_the_value_it_asks_for_is_answered_without_predicting():
    llm = ScriptedLLM()

    answer = answer_prediction(llm, None, "Predict CODP for a patient with a COPD B")

    assert "nothing to predict" in answer.text
    assert answer.predictions == ()
    assert llm.calls == 0


def test_a_code_from_a_different_field_is_not_evidence_for_a_diagnosis():
    assert "code D1 does not appear" in check_evidence(
        "Predict CODP for a patient with a COPD B", "diagnosis_code", "D1", "COPD B"
    )
    assert check_evidence("pt with dx D3", "diagnosis_code", "D3", "dx D3") is None


def test_the_matched_share_of_the_whole_table_is_a_verifiable_number():
    result = query_result(pd.DataFrame({"count": [440]}), matched=440)

    assert unsupported_numbers("440 patients, 4.4% of all 10,000", result) == []
    assert unsupported_numbers("440 patients, 5.1% of all 10,000", result) == [5.1]


FEMALES_BY_COPD = QuerySpec(
    "share",
    filters=(Filter("sex", "==", "Female"),),
    group_by=(Grouping("chronic_obstructive_pulmonary_disease"),),
    chart=True,
)


def test_same_for_another_group_repeats_the_whole_previous_query():
    follow_up = QuerySpec("count", filters=(Filter("sex", "==", "Male"),))

    spec = table_follow_up("same for males", FEMALES_BY_COPD, follow_up)

    assert spec == replace(FEMALES_BY_COPD, filters=(Filter("sex", "==", "Male"),))


def test_a_bare_chart_request_redraws_the_previous_query():
    previous = replace(FEMALES_BY_COPD, chart=False)

    spec = table_follow_up("give me a graph", previous, QuerySpec("count", chart=True))

    assert spec == FEMALES_BY_COPD


@pytest.mark.parametrize(
    ("message", "planned"),
    [
        ("chart of smokers by age", QuerySpec("count", group_by=(Grouping("age"),), chart=True)),
        ("How many smokers?", QuerySpec("count", filters=(Filter("smoker", "==", "Yes"),))),
    ],
)
def test_a_new_question_after_a_table_answer_does_not_inherit_it(message, planned):
    assert table_follow_up(message, FEMALES_BY_COPD, planned) is None


def test_asking_something_new_about_those_patients_still_replaces_the_computation():
    planned = QuerySpec("count", filters=(Filter("smoker", "==", "Yes"),))

    spec = table_follow_up("how many of those smoke?", FEMALES_BY_COPD, planned)

    assert spec.metric == "count" and spec.group_by == ()
    assert spec.filters == (Filter("sex", "==", "Female"), Filter("smoker", "==", "Yes"))


def test_a_chart_request_after_a_table_answer_is_a_follow_up_without_routing(patients):
    planned = {"conditions": [], "filters": [], "group_by": [], "metric": "count", "targets": []}
    llm = ScriptedLLM(json.dumps(planned), "Here is the chart.")  # no routing call
    previous_spec = QuerySpec("count", group_by=(Grouping("smoker"),))
    previous = AgentAnswer(
        Route.TABLE, "...", "...", "count by smoker",
        query=QueryResult(pd.DataFrame(), 0, 3, "", chart=False, spec=previous_spec),
    )  # fmt: skip

    answer = agent(llm, patients).answer("give me a graph", previous=previous)

    assert answer.query.chart is True
    assert list(answer.query.table["smoker"]) == ["No", "Yes"]


@pytest.mark.parametrize(
    ("message", "circular"),
    [
        ("What is the predicted ALT for a patient whose ALT is 31.5?", True),
        ("Can you predict the COPD class of a 60-year-old with COPD D?", True),
        ("How many patients have COPD class B?", False),  # a table question
        ("Predict ALT for a 64-year-old woman with COPD class C", False),  # COPD is an input
        ("Predict COPD and ALT for a patient with COPD B", False),  # ALT is still unknown
    ],
)
def test_circular_prediction_requests_are_caught_by_code(message, circular):
    assert (circular_reply(message) is not None) is circular


def test_a_question_naming_a_patient_id_goes_to_the_notes_without_routing(patients):
    llm = ScriptedLLM()  # any LLM call fails the test

    answer = agent(llm, patients).answer("What was the temperature of patient id PAT-0?")

    assert answer.route is Route.DOCUMENTS
    assert answer.text == "No clinical note matches patient ID PAT-0."


def test_a_circular_request_is_refused_before_routing(patients):
    llm = ScriptedLLM()  # any LLM call fails the test

    answer = agent(llm, patients).answer(
        "What is the predicted ALT for a patient whose ALT is 31.5?"
    )

    assert "nothing to predict" in answer.text
    assert answer.source == CLARIFICATION_SOURCE
