"""Build a ready-to-use agent from the project's configuration."""

from clinical_data_assistant.agent.agent import Agent
from clinical_data_assistant.config import EMBEDDING_MODEL, LLM_MODEL
from clinical_data_assistant.data.loader import load_patients
from clinical_data_assistant.documents.collection import load_collection
from clinical_data_assistant.llm.ollama_client import OllamaClient, OllamaEmbedder
from clinical_data_assistant.models.predictor import Predictor
from clinical_data_assistant.models.store import LocalModelStore
from clinical_data_assistant.tools.table_schema import patient_table_schema


def build_agent(model: str = LLM_MODEL, embedding_model: str = EMBEDDING_MODEL) -> Agent:
    """The agent with the configured LLM, the trained models, the patient table and the notes.

    Raises:
        FileNotFoundError: If the models haven't been trained yet.
    """
    embedder = OllamaEmbedder(embedding_model)
    return Agent(
        OllamaClient(model),
        Predictor(LocalModelStore().load()),
        load_patients(),
        patient_table_schema(),
        notes=load_collection(embedder, embedding_model),
        embedder=embedder,
    )
