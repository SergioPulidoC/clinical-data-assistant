"""Build a ready-to-use agent from the project's configuration."""

from data_doctor.agent.agent import Agent
from data_doctor.config import EMBEDDING_MODEL, LLM_MODEL
from data_doctor.data.loader import load_patients
from data_doctor.documents.collection import load_collection
from data_doctor.llm.ollama_client import OllamaClient, OllamaEmbedder
from data_doctor.models.predictor import Predictor
from data_doctor.models.store import LocalModelStore
from data_doctor.tools.table_schema import patient_table_schema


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
