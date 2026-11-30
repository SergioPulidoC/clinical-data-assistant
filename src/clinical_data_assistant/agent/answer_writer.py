"""Write short answers from tool results, and check in code that no number was invented."""

from clinical_data_assistant.agent.evidence import numbers_in
from clinical_data_assistant.llm.base import LLMClient
from clinical_data_assistant.tools.query_engine import QueryResult

# The writer never sees the user's question: it describes what was computed, so it can't echo
# a condition from the question that the query didn't apply.
TABLE_ANSWER_PROMPT = """You describe a result that code has already computed from a patient \
table, for a clinical analyst. Write 1 to 3 plain sentences.
Rules:
- Name the group of patients exactly as the description defines it (its conditions), in plain \
words (readmitted == 1 means "readmitted"; smoker == Yes means "smokers").
- Use only numbers that appear in the description or the result. Never calculate new numbers.
- A "share" is a fraction; you may write it as a percentage (0.296 -> 29.6%)."""

OTHER_PROMPT = """You are Clinical Data Assistant, an AI health assistant for clinical analysts. \
You can: answer questions about the hospital's patient table (counts, averages, comparisons, \
charts), predict a patient's COPD class or ALT level, and search clinical notes. Reply briefly \
and politely. You may only greet, reply to thanks, or explain what you can do. Decline every \
other request in one sentence, without doing any part of it (no poems, stories, jokes, code, \
facts or advice), and point to what you can do."""


def write_table_answer(client: LLMClient, result: QueryResult) -> str:
    """The model's description of the result, or a code-written one if it used an unknown number."""
    response = client.chat(
        [
            {"role": "system", "content": TABLE_ANSWER_PROMPT},
            {
                "role": "user",
                "content": f"Description: {result.description}\n\nResult:\n"
                f"{result.table.to_string(index=False)}",
            },
        ]
    )
    text = response.content.strip()
    if text and not unsupported_numbers(text, result):
        return text
    return fallback_table_answer(result)


def unsupported_numbers(text: str, result: QueryResult) -> list[float]:
    """Numbers in the text that don't appear in the result or its description."""
    allowed = _allowed_numbers(result)
    return [
        number
        for number in numbers_in(text)
        if not any(_matches(number, value) for value in allowed)
    ]


def fallback_table_answer(result: QueryResult) -> str:
    """A plain answer written by code, used when the model's text can't be trusted.

    Multi-row results aren't repeated in the text: whoever displays the answer shows the table.
    """
    table = result.table
    if len(table) == 1 and len(table.columns) == 1:
        column = table.columns[0]
        value = table.iloc[0, 0]
        shown = f"{value:.1%}" if column == "share" else f"{value:,}"
        return f"The {column} is {shown}."
    return "Here is the result, computed from the patient table:"


def write_other_reply(client: LLMClient, message: str) -> str:
    """A short reply for messages that aren't about patients or medicine."""
    response = client.chat(
        [{"role": "system", "content": OTHER_PROMPT}, {"role": "user", "content": message}]
    )
    return response.content.strip()


def _allowed_numbers(result: QueryResult) -> list[float]:
    numbers = [float(result.matched), float(result.total)]
    if result.total:  # the matched share of the whole table, which code can verify
        numbers += [result.matched / result.total, 100 * result.matched / result.total]
    numbers += numbers_in(result.description)
    for column in result.table.columns:
        for value in result.table[column]:
            if isinstance(value, int | float) and value == value:  # skip NaN
                numbers.append(float(value))
                if column == "share":
                    numbers.append(float(value) * 100)
    return numbers


def _matches(written: float, value: float) -> bool:
    """Equal up to the rounding a writer would reasonably apply."""
    return abs(written - value) <= max(0.051, abs(value) * 0.005)
