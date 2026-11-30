"""Train both models, save the bundle and print the held-out evaluation.

Usage: python -m clinical_data_assistant.models.train
"""

import json

from clinical_data_assistant.data.loader import load_patients
from clinical_data_assistant.models.store import LocalModelStore, ModelStore
from clinical_data_assistant.models.training import train_models


def main() -> None:
    """Train, save and report."""
    bundle = train_models(load_patients())
    store: ModelStore = LocalModelStore()
    store.save(bundle)
    print(f"Saved models to {store}")
    print(json.dumps(bundle.metrics, indent=2))


if __name__ == "__main__":
    main()
