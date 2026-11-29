"""Validated local configuration with an explicit, private root ``.env`` source."""

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ``backend`` and ``frontend`` are separate projects.  The backend composition
# root deliberately opts into this one repository-local source rather than
# relying on the current working directory.  Direct ``Settings(...)`` use in
# tests remains isolated unless a test explicitly passes ``_env_file``.
ROOT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="IGRIS_", extra="ignore")

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    frontend_origin: str = "http://localhost:3000"
    local_api_token: SecretStr | None = None
    google_oauth_client_id: str | None = None
    google_oauth_client_secret: SecretStr | None = None
    google_oauth_redirect_uri: str = "http://localhost:8000/api/v1/integrations/google/callback"
    google_oauth_state_ttl_seconds: int = Field(default=600, ge=60, le=1800)
    google_oauth_http_timeout_seconds: float = Field(default=10, gt=0, le=60)
    google_oauth_environment: Literal["development", "production"] = Field(
        default="development", validation_alias="GOOGLE_OAUTH_ENVIRONMENT"
    )
    app_timezone: str = Field(default="Asia/Karachi", validation_alias="APP_TIMEZONE")
    gmail_default_results: int = Field(default=10, ge=1, le=20)
    gmail_max_results: int = Field(default=20, ge=1, le=20)
    gmail_pagination_ttl_seconds: int = Field(default=900, ge=60, le=3600)
    gmail_pagination_max_entries: int = Field(default=256, ge=1, le=4096)
    # This intentionally has no IGRIS_ prefix. Google Cloud setup and the
    # frontend use the documented Maps variable names, while this private key
    # is read solely by FastAPI and never forwarded to Next.js.
    google_maps_server_api_key: SecretStr | None = Field(
        default=None, validation_alias="GOOGLE_MAPS_SERVER_API_KEY"
    )
    # This key is public browser configuration, but reading it here allows the
    # backend to fail closed if an operator accidentally reuses it as the
    # server-side Places credential.
    google_maps_browser_api_key: str | None = Field(
        default=None, validation_alias="NEXT_PUBLIC_GOOGLE_MAPS_API_KEY"
    )

    @field_validator("frontend_origin")
    @classmethod
    def valid_origin(cls, value: str) -> str:
        try:
            parsed = urlsplit(value)
            port = parsed.port
        except ValueError as exc:
            raise ValueError("must be an HTTP(S) origin") from exc
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
            or (port is not None and not 1 <= port <= 65535)
        ):
            raise ValueError("must be an HTTP(S) origin with no path, credentials, or query")
        return value

    @field_validator("google_oauth_redirect_uri")
    @classmethod
    def valid_google_oauth_redirect_uri(cls, value: str) -> str:
        try:
            parsed = urlsplit(value)
            port = parsed.port
        except ValueError as exc:
            raise ValueError("must be a valid OAuth callback URL") from exc
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.path != "/api/v1/integrations/google/callback"
            or (port is not None and not 1 <= port <= 65535)
        ):
            raise ValueError("must be an exact OAuth callback URL")
        if parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("non-local OAuth callback URLs must use HTTPS")
        return value

    @field_validator("app_timezone")
    @classmethod
    def valid_app_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ValueError, ZoneInfoNotFoundError) as exc:
            raise ValueError("must be a valid IANA timezone") from exc
        return value

    @model_validator(mode="after")
    def paired_google_oauth_client_configuration(self) -> "Settings":
        if (self.google_oauth_client_id is None) != (self.google_oauth_client_secret is None):
            raise ValueError("Google OAuth client ID and secret must be configured together")
        if self.google_oauth_client_id is not None and not self.google_oauth_client_id.strip():
            raise ValueError("Google OAuth client ID cannot be blank")
        if (
            self.google_maps_server_api_key is not None
            and len(self.google_maps_server_api_key.get_secret_value().strip()) < 16
        ):
            raise ValueError("Google Maps server API key cannot be blank or too short")
        return self

    @property
    def google_oauth_configured(self) -> bool:
        return (
            self.google_oauth_client_id is not None and self.google_oauth_client_secret is not None
        )

    @property
    def google_maps_configured(self) -> bool:
        if self.google_maps_server_api_key is None:
            return False
        browser = self.google_maps_browser_api_key
        return not browser or browser != self.google_maps_server_api_key.get_secret_value()

    @property
    def google_maps_keys_are_distinct(self) -> bool:
        """Whether configured browser and backend keys are safe to use together."""
        return self.google_maps_configured


@lru_cache
def get_settings() -> Settings:
    # Pydantic settings reads this file without mutating ``os.environ``.  That
    # keeps credentials server-local and prevents accidental availability to
    # child code, frontend bundles, or tests that instantiate Settings directly.
    return Settings(_env_file=ROOT_ENV_FILE, _env_file_encoding="utf-8")
