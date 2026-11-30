"""The agent: route each message, run the right tool, and label where answers come from.

Code controls the flow; the LLM only fills constrained forms and writes short summaries.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import pandas as pd

from clinical_data_assistant.agent.answer_writer import write_other_reply, write_table_answer
from clinical_data_assistant.agent.conversation import (
    refers_back,
    standalone_question,
    table_follow_up,
    user_words,
    without_references,
)
from clinical_data_assistant.agent.extraction import Extraction
from clinical_data_assistant.agent.note_filters import note_filter
from clinical_data_assistant.agent.notes_answer import answer_from_notes
from clinical_data_assistant.agent.prediction import (
    PredictionAnswer,
    answer_prediction,
    circular_reply,
)
from clinical_data_assistant.agent.query_planner import (
    UnknownValueError,
    asks_for_chart,
    plan_query,
)
from clinical_data_assistant.agent.router import Route, route_question
from clinical_data_assistant.documents.collection import NoteCollection
from clinical_data_assistant.documents.index import Hit
from clinical_data_assistant.llm.base import Embedder, LLMClient, Message
from clinical_data_assistant.models.predictor import Prediction, Predictor
from clinical_data_assistant.tools.query_engine import QueryResult, describe_filters, run_query
from clinical_data_assistant.tools.query_spec import QuerySpec, QuerySpecError
from clinical_data_assistant.tools.table_schema import TableSchema

SOURCE_LABELS: dict[Route, str] = {
    Route.TABLE: "Source: the patient table (computed by code)",
    Route.PREDICTION: "Source: the trained prediction models",
    Route.DOCUMENTS: "Source: the clinical notes",
    Route.OTHER: "Source: general conversation (no patient data used)",
}
NOTES_SOURCES: dict[str, str] = {
    "general": "Source: general medical knowledge (the clinical notes don't cover this)",
    "no_match": "Source: the clinical notes (no note matches the question)",
}
QUERY_FAILED = (
    "I couldn't turn that into a query on the patient table. Could you rephrase it, naming "
    "the patient attributes you're interested in?"
)
UNRESOLVED_FOLLOW_UP = (
    "I'm not sure what that refers to from our earlier messages. Could you ask the full "
    "question again, including the conditions you mean?"
)
CLARIFICATION_SOURCE = "Source: none (a clarifying question; nothing was computed)"


@dataclass(frozen=True)
class AgentAnswer:
    """What the user sees, plus the details a UI can show alongside it.

    Attributes:
        route: Where the question was sent.
        text: The answer.
        source: Where the answer comes from, written by code.
        question: The question as answered (with the carried-over context for follow-ups).
        query: The table result, for table answers (the UI can show it or chart it).
        predictions: The model predictions, for prediction answers.
        extraction: The patient facts behind the predictions (follow-ups build on them).
        excerpts: The note excerpts behind a notes answer (the UI can show them as citations).
    """

    route: Route
    text: str
    source: str
    question: str
    query: QueryResult | None = None
    predictions: tuple[Prediction, ...] = field(default_factory=tuple)
    extraction: Extraction | None = None
    excerpts: tuple[Hit, ...] = field(default_factory=tuple)


class Agent:
    """Answers one message at a time, given the conversation so far."""

    def __init__(
        self,
        client: LLMClient,
        predictor: Predictor,
        patients: pd.DataFrame,
        table: TableSchema,
        notes: NoteCollection,
        embedder: Embedder,
    ) -> None:
        self.client = client
        self.predictor = predictor
        self.patients = patients
        self.table = table
        self.notes = notes
        self.embedder = embedder

    def answer(
        self,
        message: str,
        history: Sequence[Message] = (),
        previous: AgentAnswer | None = None,
    ) -> AgentAnswer:
        """Route the message and answer it with the matching tool.

        A follow-up on a table or prediction answer ("those", "what if her BMI…") builds on
        that answer's query or patient facts, merged by code. Other follow-ups are rewritten by
        the LLM; if that fails, the user gets a clarifying question, never a guessed answer.
        """
        circular = circular_reply(message)
        if circular is not None:
            return AgentAnswer(Route.PREDICTION, circular, CLARIFICATION_SOURCE, message)
        if previous is not None:
            # "give me a graph" refers back to a table answer without saying "it" or "those".
            builds_on_table = refers_back(message) or asks_for_chart(message)
            previous_spec = previous.query.spec if previous.query else None
            if builds_on_table and previous.route is Route.TABLE and previous_spec is not None:
                return self._table(message, previous_spec)
            if refers_back(message) and previous.route is Route.PREDICTION and previous.predictions:
                return self._prediction(message, history, message, previous)
        question = standalone_question(self.client, history, message)
        if question is None:
            return AgentAnswer(Route.OTHER, UNRESOLVED_FOLLOW_UP, CLARIFICATION_SOURCE, message)
        # Only the notes have patient IDs and names, so code routes those questions itself.
        conditions = note_filter(question, self.notes.patient_ids(), self.notes.patient_names())
        if conditions.names_patient():
            route = Route.DOCUMENTS
        else:
            route = route_question(self.client, question)
        if route is Route.TABLE:
            return self._table(question)
        if route is Route.PREDICTION:
            return self._prediction(question, history, message)
        if route is Route.DOCUMENTS:
            return self._documents(question)
        reply = write_other_reply(self.client, message)
        return AgentAnswer(route, reply, SOURCE_LABELS[route], question)

    def _table(self, question: str, previous_spec: QuerySpec | None = None) -> AgentAnswer:
        # A follow-up's references ("of those") become plain "patients" for the planner; code
        # merges the earlier conditions back in.
        to_plan = without_references(question) if previous_spec is not None else question
        try:
            spec = plan_query(self.client, to_plan, self.table)
        except UnknownValueError as exc:
            return AgentAnswer(Route.TABLE, str(exc), CLARIFICATION_SOURCE, question)
        except QuerySpecError:
            return AgentAnswer(Route.TABLE, QUERY_FAILED, SOURCE_LABELS[Route.TABLE], question)
        shown_question = question
        follow_up = table_follow_up(question, previous_spec, spec) if previous_spec else None
        if follow_up is not None:
            spec = follow_up
            if previous_spec.filters:
                about = describe_filters(previous_spec.filters)
                shown_question = f"{question} (about the previous patients: {about})"
        result = run_query(self.patients, spec, self.table)
        text = write_table_answer(self.client, result)
        source = f"{SOURCE_LABELS[Route.TABLE]}. {result.description}"
        return AgentAnswer(Route.TABLE, text, source, shown_question, query=result)

    def _prediction(
        self,
        question: str,
        history: Sequence[Message],
        message: str,
        previous: AgentAnswer | None = None,
    ) -> AgentAnswer:
        earlier = (
            PredictionAnswer(previous.text, previous.predictions, previous.extraction)
            if previous
            else None
        )
        prediction = answer_prediction(
            self.client, self.predictor, question, user_words(history, message), earlier
        )
        shown_question = f"{question} (about the previous patient)" if previous else question
        # No predictions means a clarifying reply (which model? nothing to predict?).
        source = SOURCE_LABELS[Route.PREDICTION] if prediction.predictions else CLARIFICATION_SOURCE
        return AgentAnswer(
            Route.PREDICTION, prediction.text, source, shown_question,
            predictions=prediction.predictions, extraction=prediction.extraction,
        )  # fmt: skip

    def _documents(self, question: str) -> AgentAnswer:
        answer = answer_from_notes(self.client, self.embedder, self.notes, question)
        if answer.kind == "notes":
            cited = ", ".join(dict.fromkeys(hit.chunk.doc_id for hit in answer.excerpts))
            source = f"{SOURCE_LABELS[Route.DOCUMENTS]}: {cited}"
        else:
            source = NOTES_SOURCES[answer.kind]
        return AgentAnswer(Route.DOCUMENTS, answer.text, source, question, excerpts=answer.excerpts)
