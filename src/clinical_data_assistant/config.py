"""Project-wide settings: filesystem locations, the random seed and the LLM to use."""

import os
from pathlib import Path

# Every random step (splits, models, sampling, plots) takes this seed explicitly.
SEED: int = 0

# Chosen with the extraction eval (python -m clinical_data_assistant.evals.extraction); override
# with the environment variable to try another Ollama model.
LLM_MODEL: str = os.environ.get("CLINICAL_DATA_ASSISTANT_LLM_MODEL", "qwen3:14b")
# Chosen by benchmark and size (see docs/DESIGN_CHOICES.md); small enough to stay loaded next to
# the LLM.
EMBEDDING_MODEL: str = os.environ.get(
    "CLINICAL_DATA_ASSISTANT_EMBEDDING_MODEL", "qwen3-embedding:0.6b"
)

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
RAW_DATA_DIR: Path = PROJECT_ROOT / "data" / "raw"
PATIENT_CSV: Path = RAW_DATA_DIR / "patient_data.csv"
DOCUMENTS_DIR: Path = RAW_DATA_DIR / "documents_data" / "markdowns"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
EVALS_DIR: Path = PROJECT_ROOT / "evals"
EVAL_RESULTS_DIR: Path = ARTIFACTS_DIR / "evals"
