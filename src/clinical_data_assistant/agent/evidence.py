"""Check, in code, that every extracted value is backed by words the user actually wrote."""

import re

from clinical_data_assistant.data.schema import FLOAT_COLUMNS, INTEGER_COLUMNS, LITERAL_COLUMNS

NUMERIC_FEATURES: frozenset[str] = frozenset(INTEGER_COLUMNS + FLOAT_COLUMNS)

_UNITS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen",
]  # fmt: skip
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
WORD_NUMBERS: dict[str, int] = {word: n for n, word in enumerate(_UNITS)} | {
    word: 20 + 10 * i for i, word in enumerate(_TENS)
}
# "no meds", "none" mean a count of zero.
ZERO_WORDS: frozenset[str] = frozenset({"no", "none"})

# A number with optional "." or "," separators, unless it names a decade ("40s", "40's"):
# "in his 40s" is not an age of 40.
_NUMBER_TOKEN = re.compile(r"\d+(?:[.,]\d+)*(?![\d.,]*\d)(?!'?s\b)")


def parse_number(token: str) -> float:
    """Read a number written with either decimal convention.

    "21,3" -> 21.3 (decimal comma); "1,213" and "10,000" -> thousands; when both marks appear,
    the last one is the decimal mark ("1.213,5" and "1,213.5" -> 1213.5).
    """
    if "," in token and "." in token:
        decimal = "," if token.rfind(",") > token.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        return float(token.replace(thousands, "").replace(decimal, "."))
    for mark in (",", "."):
        if mark in token:
            groups = token.split(mark)
            if len(groups) > 2 or len(groups[-1]) == 3 and mark == ",":
                return float("".join(groups))  # thousands separators
            return float(token.replace(mark, "."))
    return float(token)


def numbers_in(text: str) -> list[float]:
    """Every number written in digits, in either decimal convention (decades excluded)."""
    return [parse_number(token) for token in _NUMBER_TOKEN.findall(text)]


# Typographic quotes, and every hyphen/dash variant (incl. the non-breaking hyphen U+2011).
_PLAIN_PUNCTUATION = str.maketrans("‘’“”‐‑‒–—−", "''\"\"------")


def plain_punctuation(text: str) -> str:
    """Replace typographic quotes and dashes with the plain ASCII characters people type."""
    return text.translate(_PLAIN_PUNCTUATION)


def normalize(text: str) -> str:
    """Lowercase, unify quotes and dashes, and collapse whitespace."""
    return re.sub(r"\s+", " ", plain_punctuation(text).lower()).strip()


def check_evidence(question: str, feature: str, value: object, evidence: str) -> str | None:
    """Return why the evidence fails, or None if it supports the value.

    The evidence must appear in the question. For numeric features, the value itself must also
    appear in the evidence, as digits or as words ("five", "seventy-two", "no" for zero).
    Decades ("40s") never count as an exact number. For code columns (diagnosis code), the
    code itself must appear in the evidence: "COPD B" is not evidence for diagnosis D1.
    """
    quote = normalize(evidence).strip(" .,;:!?\"'")
    if not quote:
        return "no evidence given"
    if quote not in normalize(question):
        return f"evidence {evidence!r} is not in the question"
    if feature in NUMERIC_FEATURES and not _mentions_number(quote, float(value)):
        return f"value {value} does not appear in evidence {evidence!r}"
    if feature in LITERAL_COLUMNS and str(value).lower() not in re.findall(r"[a-z0-9]+", quote):
        return f"code {value} does not appear in evidence {evidence!r}"
    return None


def _mentions_number(text: str, value: float) -> bool:
    zeros = [0.0] if ZERO_WORDS & set(re.findall(r"[a-z]+", text)) else []
    return any(abs(n - value) < 1e-9 for n in numbers_in(text) + _word_numbers(text) + zeros)


def _word_numbers(text: str) -> list[float]:
    """Numbers written as words, including compounds like "seventy-two"."""
    words = re.findall(r"[a-z]+", text)
    numbers: list[float] = []
    i = 0
    while i < len(words):
        number = WORD_NUMBERS.get(words[i])
        following = WORD_NUMBERS.get(words[i + 1]) if i + 1 < len(words) else None
        if number is not None and number >= 20 and following is not None and 0 < following < 10:
            numbers.append(float(number + following))  # "seventy-two" is 72 only, never 70
            i += 2
            continue
        if number is not None:
            numbers.append(float(number))
        i += 1
    return numbers
