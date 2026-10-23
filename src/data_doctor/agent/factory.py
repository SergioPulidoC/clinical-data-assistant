"""Build a ready-to-use agent from the project's configuration."""

from data_doctor.agent.agent import Agent
from data_doctor.config import LLM_MODEL
from data_doctor.data.loader import load_patients
from data_doctor.llm.ollama_client import OllamaClient
from data_doctor.models.predictor import Predictor
from data_doctor.models.store import LocalModelStore
from data_doctor.tools.table_schema import patient_table_schema


def build_agent(model: str = LLM_MODEL) -> Agent:
    """The agent with the configured LLM, the trained models and the patient table.

    Raises:
        FileNotFoundError: If the models haven't been trained yet.
    """
    return Agent(
        OllamaClient(model),
        Predictor(LocalModelStore().load()),
        load_patients(),
        patient_table_schema(),
    )
