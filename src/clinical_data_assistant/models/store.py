"""Save and load model bundles.

Local files here; an S3 or SageMaker Model Registry store can implement the same protocol.
"""

import pickle
from pathlib import Path
from typing import Protocol

from clinical_data_assistant.config import ARTIFACTS_DIR
from clinical_data_assistant.models.bundle import ModelBundle

DEFAULT_BUNDLE_PATH: Path = ARTIFACTS_DIR / "models.pkl"


class ModelStore(Protocol):
    """Where model bundles are kept."""

    def save(self, bundle: ModelBundle) -> None: ...

    def load(self) -> ModelBundle: ...


class LocalModelStore(ModelStore):
    """Stores a bundle as a pickle file on the local filesystem."""

    def __init__(self, path: Path = DEFAULT_BUNDLE_PATH) -> None:
        self.path = path

    def __str__(self) -> str:
        return str(self.path)

    def save(self, bundle: ModelBundle) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("wb") as file:
            pickle.dump(bundle, file)

    def load(self) -> ModelBundle:
        """Load the bundle. Pickle runs code on load, so only load bundles this project created.

        Raises:
            FileNotFoundError: If no bundle has been trained yet.
        """
        if not self.path.exists():
            raise FileNotFoundError(
                f"No trained models at {self.path}. "
                "Run: python -m clinical_data_assistant.models.train"
            )
        with self.path.open("rb") as file:
            return pickle.load(file)
