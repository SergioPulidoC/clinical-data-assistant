"""Answer prediction questions: extract features, predict, and explain every assumption in code."""

import re
from dataclasses import dataclass

from data_doctor.agent.extraction import Extraction, extract_features
from data_doctor.data.schema import ALT_TARGET, COPD_TARGET
from data_doctor.llm.base import LLMClient
from data_doctor.models.predictor import Prediction, Predictor

# Which model the user asked about is a fact about their words, so code decides it.
TARGET_PATTERNS: dict[str, re.Pattern[str]] = {
    COPD_TARGET: re.compile(r"copd|pulmonary|obstructive", re.IGNORECASE),
    ALT_TARGET: re.compile(r"\balt\b|aminotransferase|liver enzyme", re.IGNORECASE),
}
TARGET_NAMES: dict[str, str] = {COPD_TARGET: "COPD class", ALT_TARGET: "ALT"}

# What the EDA found, so every prediction carries the honest context.
CAVEATS: dict[str, str] = {
    COPD_TARGET: (
        "Note: in this dataset no patient attribute carries information about COPD class, so "
        "these probabilities stay close to how common each class is overall."
    ),
    ALT_TARGET: (
        "Note: in this dataset ALT is almost entirely determined by BMI; the other attributes "
        "don't change the prediction."
    ),
}
CLARIFY_TARGET = (
    "I can predict two things: the COPD class or the ALT level. Which one would you like, and "
    "for a patient with which characteristics?"
)


@dataclass(frozen=True)
class PredictionAnswer:
    """The text shown to the user and the predictions behind it."""

    text: str
    predictions: tuple[Prediction, ...]
    extraction: Extraction | None


def requested_targets(question: str) -> list[str]:
    """The targets the question names (COPD, ALT or both), in a fixed order."""
    return [target for target, pattern in TARGET_PATTERNS.items() if pattern.search(question)]


def answer_prediction(
    client: LLMClient,
    predictor: Predictor,
    question: str,
    evidence_text: str | None = None,
    previous: PredictionAnswer | None = None,
) -> PredictionAnswer:
    """Predict every requested target from the features found in the question.

    With a `previous` answer (a follow-up like "what if her BMI were 31?"), the new facts
    override the previous patient's facts, and the previous targets are reused unless the
    question names others.
    """
    previous_targets = [p.target for p in previous.predictions] if previous else []
    targets = requested_targets(question) or previous_targets
    if not targets:
        return PredictionAnswer(CLARIFY_TARGET, (), None)
    extraction = extract_features(client, question, evidence_text)
    if previous and previous.extraction:
        extraction = merge_extractions(previous.extraction, extraction)
    predictions = tuple(
        predictor.predict_copd(extraction.values)
        if target == COPD_TARGET
        else predictor.predict_alt(extraction.values)
        for target in targets
    )
    text = "\n\n".join(format_prediction(p, extraction) for p in predictions)
    return PredictionAnswer(text, predictions, extraction)


def merge_extractions(previous: Extraction, new: Extraction) -> Extraction:
    """The previous patient's facts, with anything the follow-up states replacing them."""
    values = previous.values | new.values
    return Extraction(
        values=values,
        evidence=previous.evidence | new.evidence,
        rejected={f: reason for f, reason in new.rejected.items() if f not in values},
    )


def format_prediction(prediction: Prediction, extraction: Extraction) -> str:
    """The full answer for one prediction, written by code from the prediction's own report."""
    lines = [_headline(prediction)]
    if prediction.used_inputs:
        used = [
            f"{f} = {v} (from '{extraction.evidence.get(f, '?')}')"
            for f, v in prediction.used_inputs.items()
        ]
        lines.append("Interpreted from your question: " + "; ".join(used) + ".")
    if prediction.assumed:
        assumed = [f"{f} = {v}" for f, v in prediction.assumed.items()]
        lines.append(
            "Assumed (typical values, since you didn't give them): " + "; ".join(assumed) + "."
        )
    if prediction.ignored:
        lines.append(
            "Not used by this model, so they don't change the result: "
            + ", ".join(prediction.ignored)
            + "."
        )
    if prediction.out_of_range:
        ranges = [
            f"{f} (training data: {lo:g} to {hi:g})"
            for f, (lo, hi) in prediction.out_of_range.items()
        ]
        lines.append("Outside the range the model was trained on: " + "; ".join(ranges) + ".")
    rejected = [f for f in extraction.rejected if f not in prediction.used_inputs]
    if rejected:
        lines.append(
            "Couldn't confirm from your words, so treated as not given: "
            + ", ".join(rejected)
            + "."
        )
    lines.append(CAVEATS[prediction.target])
    if prediction.assumed:
        lines.append("Tell me any of the assumed values and I'll update the prediction.")
    return "\n".join(lines)


def _headline(prediction: Prediction) -> str:
    name = TARGET_NAMES[prediction.target]
    if prediction.probabilities is not None:
        ranked = sorted(prediction.probabilities.items(), key=lambda kv: kv[1], reverse=True)
        shares = ", ".join(f"{cls} {p:.0%}" for cls, p in ranked)
        return f"Predicted {name}: most likely {ranked[0][0]} ({shares})."
    return f"Predicted {name}: {prediction.value:.2f}."
