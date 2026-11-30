"""Turn a follow-up message into a standalone question, using the conversation so far."""

import json
import re
from collections.abc import Sequence

from clinical_data_assistant.agent.query_planner import asks_for_chart
from clinical_data_assistant.llm.base import JsonSchema, LLMClient, Message
from clinical_data_assistant.tools.query_spec import QuerySpec, merge_follow_up, repeat_follow_up

CONDENSE_PROMPT = """You rewrite the user's latest message as a standalone question, using the \
conversation for context, so it can be understood without the earlier messages. Keep every \
fact, number and condition the user gave. Never answer it.
The message refers back to the conversation (words such as those, them, these patients, that \
group, the same, it, her, also, what about, what if): replace each reference with what it \
refers to, carrying over every earlier condition. Copy the context you add word for word from \
their earlier messages."""

CONDENSE_SCHEMA: JsonSchema = {
    "type": "object",
    "properties": {"question": {"type": "string"}},
    "required": ["question"],
}

# Words that point back to the conversation. Without them, a message is used exactly as typed.
REFERS_BACK = re.compile(
    r"\b(those|these|them|they|their|theirs|it|its|her|hers|him|his|she|he|same|also|too|"
    r"instead|that group|that patient|what about|how about|what if|and how|and what|and the)\b",
    re.IGNORECASE,
)


def refers_back(message: str) -> bool:
    """True if the message points back to earlier messages and needs rewriting."""
    return REFERS_BACK.search(message) is not None


# Words that ask the previous question again for other patients ("same for males").
REPEATS = re.compile(r"\b(same|also|too|instead|what about|how about)\b", re.IGNORECASE)


def table_follow_up(message: str, previous: QuerySpec, planned: QuerySpec) -> QuerySpec | None:
    """How a message after a table answer builds on that query, or None if it's a new question.

    "Same for males" and "give me a graph" repeat the previous query (other patients, or as a
    chart); "how many of those were readmitted?" computes something new about those patients.
    """
    chart_only = asks_for_chart(message) and not planned.filters and not planned.group_by
    if REPEATS.search(message) or chart_only:
        return repeat_follow_up(previous, planned)
    if refers_back(message):
        return merge_follow_up(previous, planned)
    return None


# "of those", "them", "these patients"... in a follow-up about the same patients.
_GROUP_REFERENCE = re.compile(
    r"\b(?:of\s+)?(?:those|these|them|they)(?:\s+patients|\s+people|\s+ones)?\b", re.IGNORECASE
)


def without_references(message: str) -> str:
    """The follow-up with references to earlier patients replaced by plain "patients".

    Code merges the earlier conditions in; the planner just gets a plain question
    ("how many of those were readmitted?" -> "how many patients were readmitted?").
    """
    return _GROUP_REFERENCE.sub("patients", message)


RETRY_NOTE = (
    "The latest message is a follow-up: it is NOT standalone. You must rewrite it, adding the "
    "earlier conditions it refers to."
)


def standalone_question(client: LLMClient, history: Sequence[Message], message: str) -> str | None:
    """The message rewritten to stand on its own, exactly as typed if it doesn't need it, or
    None if it refers back but couldn't be rewritten (the agent then asks the user to restate).

    Code decides whether to rewrite (words that refer back), so standalone messages keep the
    user's exact words. Only the user's earlier messages are shown: the conditions live there,
    and the assistant's answers would invite the model to copy result numbers into the question.
    A rewrite that comes back unchanged failed, so it's retried once with an explicit note.
    """
    earlier = [turn["content"] for turn in history if turn["role"] == "user"]
    if not earlier or not refers_back(message):
        return message
    for note in ("", RETRY_NOTE):
        rewritten = _rewrite(client, earlier, message, note)
        if rewritten and _comparable(rewritten) != _comparable(message):
            return rewritten
    return None


def _rewrite(client: LLMClient, earlier: Sequence[str], message: str, note: str) -> str | None:
    transcript = "\n".join(f"user: {text}" for text in earlier)
    prompt = f"Conversation:\n{transcript}\n\nLatest: {message}" + (f"\n\n{note}" if note else "")
    response = client.chat(
        [{"role": "system", "content": CONDENSE_PROMPT}, {"role": "user", "content": prompt}],
        response_schema=CONDENSE_SCHEMA,
    )
    try:
        return json.loads(response.content)["question"].strip() or None
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return None


def _comparable(text: str) -> str:
    """Lowercase letters and digits only, so a repunctuated rewrite counts as unchanged."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def user_words(history: Sequence[Message], message: str) -> str:
    """Everything the user typed in the conversation: the text evidence is checked against."""
    return "\n".join([t["content"] for t in history if t["role"] == "user"] + [message])
