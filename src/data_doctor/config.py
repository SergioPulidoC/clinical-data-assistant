"""Project-wide settings: filesystem locations and the random seed."""

from pathlib import Path

# Every random step (splits, models, sampling, plots) takes this seed explicitly.
SEED: int = 0

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
RAW_DATA_DIR: Path = PROJECT_ROOT / "data" / "raw"
PATIENT_CSV: Path = RAW_DATA_DIR / "patient_data.csv"
DOCUMENTS_DIR: Path = RAW_DATA_DIR / "documents_data" / "markdowns"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
