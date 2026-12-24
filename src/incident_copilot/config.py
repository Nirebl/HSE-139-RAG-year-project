from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Incident Copilot"
    app_version: str = "0.1.0"

    allow_development_storage: bool = False
    search_enabled: bool = True

    database_url: SecretStr = Field(default=SecretStr(""), min_length=1)
    jwt_secret_key: SecretStr = Field(default=SecretStr(""), min_length=32)

    jwt_issuer: str = "incident-copilot"
    jwt_audience: str = "incident-copilot-api"

    access_token_expire_minutes: int = Field(default=30, ge=1, le=60)
