import json
import re
from collections.abc import Sequence
from dataclasses import replace
from datetime import date

import pytest

from clinical_data_assistant.agent.grader import grade
from clinical_data_assistant.agent.note_filters import NoteFilter, note_filter
from clinical_data_assistant.agent.notes_answer import (
    GENERAL_KNOWLEDGE_LABEL,
    answer_from_notes,
    take_turns,
)
from clinical_data_assistant.agent.notes_writer import answer_problems, quoted_answer
from clinical_data_assistant.documents.chunks import build_chunks
from clinical_data_assistant.documents.collection import NoteCollection
from clinical_data_assistant.documents.index import Hit, VectorIndex
from clinical_data_assistant.documents.parsing import Note
from clinical_data_assistant.llm.base import ChatResponse, Embedder, JsonSchema, LLMClient, Message

VOCABULARY = ["heart", "attack", "aspirin", "allergies", "diabetes", "metformin", "symptoms"]


class WordCountEmbedder(Embedder):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [
            [float(re.findall(r"[a-z]+", t.lower()).count(w)) for w in VOCABULARY] for t in texts
        ]


class ScriptedLLM(LLMClient):
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[JsonSchema] | None = None,
        response_schema: JsonSchema | None = None,
    ) -> ChatResponse:
        self.prompts.append(messages[-1]["content"])
        assert self.replies, "the LLM was called more times than scripted"
        return ChatResponse(content=self.replies.pop(0))


def note(
    doc_id: str,
    age: int,
    sections: dict[str, str],
    sex: str = "Female",
    patient_id: str | None = None,
) -> Note:
    birth = date(1980, 1, 1)
    return Note(doc_id, "t", "discharge summary", sections, sex, birth, None, age, patient_id)


NOTES = [
    note("doc_mi", 52, {"Diagnosis": "heart attack", "Medications": "aspirin 81 mg"}),
    note("doc_dm", 45, {"Diagnosis": "diabetes", "Treatment Plan": "metformin 500 mg"}),
    note("doc_hx", 38, {"Past Medical History": "seasonal allergies"}),
]


def collection_of(notes: list[Note]) -> NoteCollection:
    chunks = build_chunks(notes)
    index = VectorIndex.build(chunks, WordCountEmbedder(), "fake")
    return NoteCollection({n.doc_id: n for n in notes}, chunks, index)


@pytest.fixture
def collection() -> NoteCollection:
    return collection_of(NOTES)


def graded(relevant: list[str], specific: bool) -> str:
    return json.dumps({"relevant": relevant, "about_specific_patients": specific})


# --- filters ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Treatment plan for diabetic patients over 60", NoteFilter(min_age=61)),
        ("women aged 30 to 40 with asthma", NoteFilter(30, 40, "Female")),
        ("pts at least 50 years old", NoteFilter(min_age=50)),
        ("patients younger than 35", NoteFilter(max_age=34)),
        ("diabetic for more than 5 years", NoteFilter()),  # a duration, not an age
        ("What meds was she taking?", NoteFilter()),  # a pronoun, not a filter
        ("Heart rate of the patient with the id PAT-000?", NoteFilter(patient_id="PAT-000")),
        ("Vitals for pat-789012", NoteFilter(patient_id="PAT-789012")),  # a known ID
        ("What is patient P-12 taking?", NoteFilter(patient_id="P-12")),
        ("COPD risk for a patient 55 years old", NoteFilter()),  # an age, not an ID
        ("What is the patient ID of the heart attack patient?", NoteFilter()),
        (
            "Blood pressure of id PAT-789012 named sarah miller?",
            NoteFilter(patient_id="PAT-789012", patient_name="Sarah Miller"),
        ),
        ("Meds of Erica Jane Smith", NoteFilter(patient_name="Erica Jane Smith")),  # longest
    ],
)
def test_patient_conditions_are_read_from_the_question(question, expected):
    names = ["Sarah Miller", "Jane Smith", "Erica Jane Smith"]
    assert note_filter(question, ["PAT-789012", "PAT-45678"], names) == expected


def test_patient_ids_match_whatever_their_case():
    assert NoteFilter(patient_id="pat-1").matches(note("d", 40, {}, patient_id="PAT-1"))
    assert not NoteFilter(patient_id="PAT-1").matches(note("d", 40, {}, patient_id="PAT-12"))
    assert not NoteFilter(patient_id="PAT-1").matches(note("d", 40, {}))


def test_notes_without_a_known_age_never_match_an_age_condition():
    unknown = note("d", 0, {})
    unknown = Note(**{**unknown.__dict__, "age": None})

    assert not NoteFilter(min_age=30).matches(unknown)
    assert NoteFilter(sex="Female").matches(unknown)


# --- grader ----------------------------------------------------------------------------------


def test_the_grader_keeps_only_the_hits_it_names(collection):
    hits = collection.index.search("heart attack", WordCountEmbedder(), k=3)
    llm = ScriptedLLM(graded(["C2"], True))

    grading = grade(llm, "heart attack meds?", hits)

    assert grading.relevant == [hits[1]]
    assert "[C1]" in llm.prompts[0] and "[C3]" in llm.prompts[0]


def test_a_malformed_grading_keeps_nothing(collection):
    hits = collection.index.search("heart attack", WordCountEmbedder(), k=2)

    assert grade(ScriptedLLM("oops"), "q", hits).relevant == []


# --- writer checks ---------------------------------------------------------------------------


def hits_for(collection: NoteCollection, doc_id: str) -> list[Hit]:
    return [Hit(c, 1.0) for c in collection.chunks if c.doc_id == doc_id]


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("Aspirin 81 mg [doc_mi].", None),
        ("Aspirin 81 mg.", "no citation"),
        ("Aspirin 81 mg [doc_mi][doc_other].", "cites unknown note doc_other"),
        ("Aspirin 325 mg [doc_mi].", "number 325 isn't in the excerpts"),
    ],
)
def test_answers_need_real_citations_and_numbers(collection, text, problem):
    hits = hits_for(collection, "doc_mi")
    problems = answer_problems(text, "What meds?", hits, collection.notes)

    assert problems == ([] if problem is None else [problem])


def test_the_fallback_quotes_the_excerpts_by_note(collection):
    text = quoted_answer(hits_for(collection, "doc_mi"), collection.notes)

    assert "[doc_mi] female, 52 years old" in text
    assert "aspirin 81 mg" in text


# --- the flow --------------------------------------------------------------------------------


def test_relevant_excerpts_give_a_cited_answer(collection):
    llm = ScriptedLLM(graded(["C1", "C2"], True), "Aspirin 81 mg [doc_mi].")

    answer = answer_from_notes(llm, WordCountEmbedder(), collection, "heart attack aspirin?")

    assert answer.kind == "notes"
    assert answer.text == "Aspirin 81 mg [doc_mi]."


def test_general_questions_with_nothing_relevant_get_labeled_general_knowledge(collection):
    llm = ScriptedLLM(graded([], False), "Sneezing and itchy eyes.")

    answer = answer_from_notes(llm, WordCountEmbedder(), collection, "allergies symptoms?")

    assert answer.kind == "general"
    assert answer.text.startswith(GENERAL_KNOWLEDGE_LABEL)


def test_an_age_condition_nobody_meets_says_who_does_match(collection):
    llm = ScriptedLLM(graded(["C1", "C2"], True))  # only the unfiltered search gets graded

    answer = answer_from_notes(
        llm, WordCountEmbedder(), collection, "metformin for diabetes patients over 60?"
    )

    assert answer.kind == "no_match"
    assert "No clinical note matches patients aged 61 or older" in answer.text
    assert "aged 45" in answer.text


SHARED_ID = [
    note("doc_a", 36, {"Medications": "aspirin 81 mg"}, patient_id="PAT-7"),
    note("doc_b", 48, {"Medications": "metformin 500 mg"}, patient_id="PAT-7"),
    note("doc_c", 52, {"Medications": "aspirin 81 mg"}, patient_id="PAT-9"),
]


def test_a_patient_id_restricts_the_search_to_that_patients_notes():
    llm = ScriptedLLM(graded(["C1", "C2"], True), "Aspirin [doc_a]. Metformin [doc_b].")

    answer = answer_from_notes(llm, WordCountEmbedder(), collection_of(SHARED_ID), "PAT-7 meds?")

    assert {hit.chunk.doc_id for hit in answer.excerpts} == {"doc_a", "doc_b"}
    assert "doc_c" not in llm.prompts[0]  # never shown to the grader
    assert answer.text.startswith("2 different notes match patient ID PAT-7")


def test_an_id_no_note_has_gets_no_answer_without_searching():
    answer = answer_from_notes(
        ScriptedLLM(), WordCountEmbedder(), collection_of(SHARED_ID), "meds of patient id PAT-0?"
    )

    assert answer.kind == "no_match"
    assert answer.text.startswith("No clinical note matches patient ID PAT-0")


def test_an_id_and_a_name_must_both_match():
    named = [
        replace(n, patient_name=name)
        for n, name in zip(SHARED_ID, ["Ann Lee", "Bea Roe", "Ann Lee"], strict=True)
    ]
    llm = ScriptedLLM(graded(["C1"], True), "Aspirin [doc_a].")

    answer = answer_from_notes(
        llm, WordCountEmbedder(), collection_of(named), "PAT-7 Ann Lee aspirin?"
    )

    assert {hit.chunk.doc_id for hit in answer.excerpts} == {"doc_a"}
    assert answer.text == "Aspirin [doc_a]."  # one note: nothing shared to warn about


def test_the_patient_line_shown_to_the_writer_backs_its_numbers():
    shared = collection_of(SHARED_ID)
    hits = hits_for(shared, "doc_c")
    text = "The 52-year-old patient PAT-9 takes aspirin 81 mg [doc_c]."

    assert answer_problems(text, "Meds of PAT-9?", hits, shared.notes) == []
    assert "patient ID PAT-9" in quoted_answer(hits, shared.notes)  # the fallback names it


def test_an_answer_must_cite_every_note_the_grader_kept():
    shared = collection_of(SHARED_ID)
    hits = hits_for(shared, "doc_a") + hits_for(shared, "doc_b")

    problems = answer_problems("Aspirin 81 mg [doc_a].", "Meds?", hits, shared.notes)

    assert problems == ["skips note doc_b"]


def test_each_named_patients_note_takes_its_turn_in_the_candidates():
    chunks = collection_of(NOTES).chunks
    ranked = [Hit(c, 1.0) for c in chunks if c.doc_id == "doc_mi"] + [
        Hit(c, 0.5) for c in chunks if c.doc_id == "doc_dm"
    ]

    turns = take_turns(ranked, 3)

    assert [h.chunk.doc_id for h in turns] == ["doc_mi", "doc_dm", "doc_mi"]
