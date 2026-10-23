"""The Data Doctor agent: route each message, run the right tool, and label where answers come from.

Code controls the flow; the LLM only fills constrained forms and writes short summaries.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import pandas as pd

from data_doctor.agent.answer_writer import write_other_reply, write_table_answer
from data_doctor.agent.conversation import refers_back, standalone_question, user_words
from data_doctor.agent.extraction import Extraction
from data_doctor.agent.prediction import PredictionAnswer, answer_prediction
from data_doctor.agent.query_planner import UnknownValueError, plan_query
from data_doctor.agent.router import Route, route_question
from data_doctor.llm.base import LLMClient, Message
from data_doctor.models.predictor import Prediction, Predictor
from data_doctor.tools.query_engine import QueryResult, describe_filters, run_query
from data_doctor.tools.query_spec import QuerySpec, QuerySpecError, merge_follow_up
from data_doctor.tools.table_schema import TableSchema

SOURCE_LABELS: dict[Route, str] = {
    Route.TABLE: "Source: the patient table (computed by code)",
    Route.PREDICTION: "Source: the trained prediction models",
    Route.DOCUMENTS: "Source: the clinical notes",
    Route.OTHER: "Source: general conversation (no patient data used)",
}
DOCUMENTS_PENDING = (
    "That question needs the clinical notes. Searching them is not available yet in this "
    "version of Data Doctor."
)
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
    """

    route: Route
    text: str
    source: str
    question: str
    query: QueryResult | None = None
    predictions: tuple[Prediction, ...] = field(default_factory=tuple)
    extraction: Extraction | None = None


class Agent:
    """Answers one message at a time, given the conversation so far."""

    def __init__(
        self,
        client: LLMClient,
        predictor: Predictor,
        patients: pd.DataFrame,
        table: TableSchema,
    ) -> None:
        self.client = client
        self.predictor = predictor
        self.patients = patients
        self.table = table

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
        if previous is not None and refers_back(message):
            if previous.route is Route.TABLE and previous.query and previous.query.spec:
                return self._table(message, previous.query.spec)
            if previous.route is Route.PREDICTION and previous.predictions:
                return self._prediction(message, history, message, previous)
        question = standalone_question(self.client, history, message)
        if question is None:
            return AgentAnswer(Route.OTHER, UNRESOLVED_FOLLOW_UP, CLARIFICATION_SOURCE, message)
        route = route_question(self.client, question)
        if route is Route.TABLE:
            return self._table(question)
        if route is Route.PREDICTION:
            return self._prediction(question, history, message)
        if route is Route.DOCUMENTS:
            return AgentAnswer(route, DOCUMENTS_PENDING, SOURCE_LABELS[route], question)
        reply = write_other_reply(self.client, message)
        return AgentAnswer(route, reply, SOURCE_LABELS[route], question)

    def _table(self, question: str, previous_spec: QuerySpec | None = None) -> AgentAnswer:
        try:
            spec = plan_query(self.client, question, self.table)
        except UnknownValueError as exc:
            return AgentAnswer(Route.TABLE, str(exc), CLARIFICATION_SOURCE, question)
        except QuerySpecError:
            return AgentAnswer(Route.TABLE, QUERY_FAILED, SOURCE_LABELS[Route.TABLE], question)
        shown_question = question
        if previous_spec is not None:
            spec = merge_follow_up(previous_spec, spec)
            if previous_spec.filters:
                about = describe_filters(previous_spec.filters)
                shown_question = f"{question} (about the previous patients: {about})"
        result = run_query(self.patients, spec, self.table)
        text = write_table_answer(self.client, question, result)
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
