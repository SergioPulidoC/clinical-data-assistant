"""The "how was this answered" details shown under an answer: inputs, excerpts and steps."""

import pandas as pd

from clinical_data_assistant.agent.extraction import Extraction
from clinical_data_assistant.documents.index import Hit
from clinical_data_assistant.models.predictor import Prediction


def prediction_inputs(prediction: Prediction, extraction: Extraction | None) -> pd.DataFrame:
    """One row per input: its value and how it was handled (given, assumed or ignored)."""
    evidence = extraction.evidence if extraction is not None else {}
    rows = []
    for feature, value in prediction.used_inputs.items():
        how = f'from your message: "{evidence[feature]}"' if feature in evidence else "given"
        if feature in prediction.out_of_range:
            low, high = prediction.out_of_range[feature]
            how += f" (outside the training range {low:g} to {high:g})"
        rows.append((feature, value, how))
    rows += [(f, v, "not given: typical value assumed") for f, v in prediction.assumed.items()]
    rows += [(f, v, "ignored: the model doesn't use it") for f, v in prediction.ignored.items()]
    return pd.DataFrame(rows, columns=["input", "value", "how it was handled"]).astype(
        {"value": str}
    )


def rejected_inputs(extraction: Extraction | None) -> list[str]:
    """Values the language model read but code dropped, because the message doesn't say them."""
    if extraction is None:
        return []
    return [f"{feature}: {reason}" for feature, reason in extraction.rejected.items()]


def excerpt_title(hit: Hit) -> str:
    """Which note and section an excerpt comes from, and how similar it was to the question."""
    return f"{hit.chunk.doc_id} · {hit.chunk.section} (similarity {hit.score:.2f})"
