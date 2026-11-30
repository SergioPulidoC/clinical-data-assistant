"""The web app: chat with the agent, with charts and the sources behind each answer.

Usage: streamlit run src/clinical_data_assistant/app/main.py
"""

import time
from dataclasses import dataclass

import streamlit as st

from clinical_data_assistant.agent.agent import Agent, AgentAnswer
from clinical_data_assistant.agent.factory import build_agent
from clinical_data_assistant.agent.session import ChatSession
from clinical_data_assistant.app.charts import NO_CHART_NOTE, probability_figure, query_figure
from clinical_data_assistant.app.details import excerpt_title, prediction_inputs, rejected_inputs
from clinical_data_assistant.config import EMBEDDING_MODEL, LLM_MODEL
from clinical_data_assistant.evals.brief_check import FOLLOW_UP
from clinical_data_assistant.evals.routing_generation import BRIEF_QUESTIONS

EXAMPLES: list[str] = [question for question, _ in BRIEF_QUESTIONS.values()] + list(FOLLOW_UP)
INTRO = (
    "Ask about the patient table, request a COPD or ALT prediction, or ask about the clinical "
    "notes. Every answer says where it comes from; open **How this was answered** to check it."
)


@dataclass(frozen=True)
class Turn:
    """One exchange, kept so the page can redraw the conversation."""

    message: str
    answer: AgentAnswer
    seconds: float


@st.cache_resource(show_spinner="Loading the data, the models and the notes index...")
def load_agent() -> Agent:
    """Built once per server, shared by every browser session (the agent keeps no state)."""
    return build_agent()


def conversation() -> tuple[ChatSession, list[Turn]]:
    """This browser session's conversation, created on its first visit."""
    if "session" not in st.session_state:
        st.session_state.session = ChatSession(load_agent())
        st.session_state.turns = []
    return st.session_state.session, st.session_state.turns


def show_answer(turn: Turn, key: str) -> None:
    """The answer text, its table or chart, its source and the details behind it."""
    answer = turn.answer
    if answer.question != turn.message:
        st.caption(f"Understood as: {answer.question}")
    st.markdown(answer.text)
    show_result(answer, key)
    st.caption(f"{answer.source} · {answer.route.value} route · {turn.seconds:.1f}s")
    show_details(answer, key)


def show_result(answer: AgentAnswer, key: str) -> None:
    """A chart if one was asked for, otherwise the result table when it has several rows."""
    if answer.query is not None:
        figure = query_figure(answer.query) if answer.query.chart else None
        if figure is not None:
            st.plotly_chart(figure, key=f"{key}-query")
        elif len(answer.query.table) > 1:
            st.dataframe(answer.query.table, hide_index=True)
        if answer.query.chart and figure is None:
            st.caption(NO_CHART_NOTE)
    for n, prediction in enumerate(answer.predictions):
        figure = probability_figure(prediction)
        if figure is not None:
            st.plotly_chart(figure, key=f"{key}-prediction-{n}")


def show_details(answer: AgentAnswer, key: str) -> None:
    """What code ran, which inputs were used or assumed, and the note excerpts quoted."""
    if answer.query is None and not answer.predictions and not answer.excerpts:
        return
    with st.expander("How this was answered"):
        if answer.query is not None:
            st.markdown(f"**Query run by code:** {answer.query.description}")
            st.dataframe(answer.query.table, hide_index=True, key=f"{key}-table")
        for prediction in answer.predictions:
            st.markdown(f"**Inputs for {prediction.target}**")
            st.dataframe(prediction_inputs(prediction, answer.extraction), hide_index=True)
        for problem in rejected_inputs(answer.extraction):
            st.caption(f"Dropped (not in your message): {problem}")
        for hit in answer.excerpts:
            st.markdown(f"**{excerpt_title(hit)}**")
            st.markdown(hit.chunk.body)


def ask(chat: ChatSession, turns: list[Turn], message: str) -> None:
    """Answer a new message and add it to the conversation."""
    with st.chat_message("user"):
        st.markdown(message)
    with st.chat_message("assistant"):
        start = time.perf_counter()
        with st.spinner("Thinking..."):
            try:
                answer = chat.ask(message)
            except Exception as error:  # noqa: BLE001 - show any failure (e.g. Ollama down), don't crash
                st.error(f"Something went wrong while answering: {error}")
                return
        turn = Turn(message, answer, time.perf_counter() - start)
        turns.append(turn)
        show_answer(turn, key=f"turn-{len(turns) - 1}")


def main() -> None:
    """Draw the page: examples in the sidebar, the conversation, then the chat box."""
    st.set_page_config(page_title="Clinical Data Assistant", page_icon="🩺")
    st.title("Clinical Data Assistant")
    st.caption(INTRO)
    try:
        chat, turns = conversation()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()
    clicked = None
    with st.sidebar:
        st.header("Try the brief's questions")
        for question in EXAMPLES:
            if st.button(question, width="stretch"):
                clicked = question
        st.divider()
        if st.button("New conversation", type="primary", width="stretch"):
            chat.reset()
            turns.clear()
        st.caption(f"Runs locally with Ollama: {LLM_MODEL}, embeddings {EMBEDDING_MODEL}.")
    for n, turn in enumerate(turns):
        with st.chat_message("user"):
            st.markdown(turn.message)
        with st.chat_message("assistant"):
            show_answer(turn, key=f"turn-{n}")
    message = st.chat_input("Ask Clinical Data Assistant...") or clicked
    if message:
        ask(chat, turns, message)


main()
