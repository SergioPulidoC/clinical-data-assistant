import pandas as pd

from clinical_data_assistant.agent.agent import AgentAnswer
from clinical_data_assistant.agent.router import Route
from clinical_data_assistant.chat import format_answer
from clinical_data_assistant.tools.query_engine import QueryResult


def table_answer(table: pd.DataFrame, question: str, chart: bool = False) -> AgentAnswer:
    result = QueryResult(table=table, matched=10, total=10, description="", chart=chart)
    return AgentAnswer(Route.TABLE, "Here it is.", "Source: table", question, query=result)


def test_single_values_show_only_the_sentence_and_source():
    answer = table_answer(pd.DataFrame({"count": [2961]}), "How many smokers?")

    assert format_answer("How many smokers?", answer) == "Here it is.\n-- Source: table"


def test_grouped_results_show_the_table_and_a_chart_note():
    table = pd.DataFrame({"sex": ["Female", "Male"], "count": [3, 4]})
    answer = table_answer(table, "Chart of patients by sex", chart=True)

    text = format_answer("Chart of patients by sex", answer)

    assert "Female" in text and "Male" in text
    assert "the app draws it" in text


def test_rewritten_follow_ups_say_how_they_were_understood():
    answer = table_answer(
        pd.DataFrame({"count": [440]}), "How many smokers over 60 were readmitted?"
    )

    text = format_answer("and those readmitted?", answer)

    assert text.startswith("(understood as: How many smokers over 60 were readmitted?)")
