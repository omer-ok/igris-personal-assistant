"""External configuration for OpenAI Responses API-backed agent models.

Both configured models use one server-only API key.  The caller decides which
named model is appropriate for Supervisor versus Personal Agent work; no
provider request is made until the agent is invoked.
"""

from functools import lru_cache
from typing import Annotated, Protocol

from langchain_openai import ChatOpenAI
from pydantic import Field, SecretStr, StringConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.config import ROOT_ENV_FILE


class OpenAIModelConfiguration(Protocol):
    """The minimal private server-side configuration accepted by the factory."""

    model: str
    model_timeout_seconds: float
    openai_api_key: SecretStr | None


class ModelSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="IGRIS_", extra="ignore")

    model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    model_timeout_seconds: Annotated[float, Field(gt=0, le=300)] = 30.0
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")


class SpecialistModelSettings(BaseSettings):
    """Personal Agent model configuration; its name is intentionally distinct."""

    model_config = SettingsConfigDict(extra="ignore")

    model: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ] = Field(validation_alias="SPECIALIST_MODEL")
    model_timeout_seconds: Annotated[float, Field(gt=0, le=300)] = Field(
        default=30.0, validation_alias="IGRIS_MODEL_TIMEOUT_SECONDS"
    )
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")


@lru_cache
def get_supervisor_model_settings() -> ModelSettings:
    return ModelSettings(_env_file=ROOT_ENV_FILE, _env_file_encoding="utf-8")


@lru_cache
def get_specialist_model_settings() -> SpecialistModelSettings:
    return SpecialistModelSettings(_env_file=ROOT_ENV_FILE, _env_file_encoding="utf-8")


def create_openai_model(settings: OpenAIModelConfiguration) -> ChatOpenAI:
    """Create a bounded OpenAI Responses API model without SDK retries.

    ``SecretStr`` is passed directly to the SDK so this composition boundary
    never serializes, logs, or exposes the key to agents or the frontend.
    """
    if settings.openai_api_key is None or not settings.openai_api_key.get_secret_value().strip():
        raise ValueError("OpenAI API key is not configured")
    return ChatOpenAI(
        model=settings.model,
        timeout=settings.model_timeout_seconds,
        max_retries=0,
        store=False,
        api_key=settings.openai_api_key,
        use_responses_api=True,
    )
