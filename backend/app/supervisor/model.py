"""External configuration for the optional OpenAI Supervisor model.

Choose a model supporting both native structured outputs and tool calling.
No provider request is made until the agent is invoked.
"""

from typing import Annotated

from langchain_openai import ChatOpenAI
from pydantic import Field, StringConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="IGRIS_", extra="ignore")

    model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    model_timeout_seconds: Annotated[float, Field(gt=0, le=300)] = 30.0


def create_openai_model(settings: ModelSettings) -> ChatOpenAI:
    """Use OPENAI_API_KEY from the process environment, without storing it here."""
    return ChatOpenAI(
        model=settings.model,
        timeout=settings.model_timeout_seconds,
        max_retries=0,
        store=False,
    )
