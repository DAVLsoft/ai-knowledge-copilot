from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    project_name: str = "AI Knowledge Copilot"
    environment: Literal["local", "staging", "production"] = "local"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"
    backend_cors_origins: list[str] = []

    uploads_dir: Path = Path("uploads")

    jwt_secret_key: SecretStr
    jwt_access_token_expire_minutes: int = Field(default=30, gt=0)
    jwt_refresh_token_expire_days: int = Field(default=7, gt=0)

    auth_refresh_cookie_secure: bool = True
    auth_refresh_cookie_samesite: Literal["lax", "strict", "none"] = "lax"
    auth_refresh_cookie_path: str = "/api/v1"
    auth_refresh_cookie_max_age: int | None = Field(default=None, gt=0)

    auth_rate_limit_window_seconds: int = Field(default=60, gt=0)
    auth_login_rate_limit: int = Field(default=5, gt=0)
    auth_register_rate_limit: int = Field(default=3, gt=0)
    auth_refresh_rate_limit: int = Field(default=10, gt=0)

    document_upload_rate_limit: int = Field(default=10, gt=0)
    document_retry_rate_limit: int = Field(default=5, gt=0)
    document_rate_limit_window_seconds: int = Field(default=60, gt=0)

    workspace_max_per_user: int = Field(default=3, ge=1)
    max_documents_per_workspace: int = Field(default=10, ge=1)
    max_chats_per_workspace: int = Field(default=10, ge=1)
    max_messages_per_chat: int = Field(default=200, ge=2)
    chat_rate_limit_per_minute: int = Field(default=15, gt=0)

    @field_validator("jwt_secret_key")
    @classmethod
    def validate_jwt_secret(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value().encode("utf-8")) < 32:
            raise ValueError("JWT_SECRET_KEY must contain at least 32 bytes")
        return value

    @model_validator(mode="after")
    def validate_refresh_cookie_settings(self) -> "Settings":
        if self.auth_refresh_cookie_samesite == "none" and not self.auth_refresh_cookie_secure:
            raise ValueError("SameSite=None requires Secure=True")

        if self.environment == "production" and not self.auth_refresh_cookie_secure:
            raise ValueError("Refresh cookie Secure must be enabled in production")

        return self

    @model_validator(mode="after")
    def validate_cors_origins(self) -> "Settings":
        if "*" in self.backend_cors_origins:
            raise ValueError("BACKEND_CORS_ORIGINS must list explicit origins, not '*'")

        return self

    @model_validator(mode="after")
    def validate_document_lease_settings(self) -> "Settings":
        if self.document_lease_heartbeat_interval_seconds >= self.document_pending_timeout_seconds:
            raise ValueError(
                "DOCUMENT_LEASE_HEARTBEAT_INTERVAL_SECONDS must be less "
                "than DOCUMENT_PENDING_TIMEOUT_SECONDS"
            )

        return self

    @property
    def refresh_cookie_max_age(self) -> int:
        if self.auth_refresh_cookie_max_age is not None:
            return self.auth_refresh_cookie_max_age

        return self.jwt_refresh_token_expire_days * 24 * 60 * 60

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str
    postgres_password: SecretStr
    postgres_db: str

    document_pending_timeout_seconds: int = Field(default=300, gt=0)
    document_recovery_interval_seconds: int = Field(default=60, gt=0)
    document_lease_heartbeat_interval_seconds: int = Field(default=60, gt=0)
    db_connect_timeout_seconds: int = Field(default=3, gt=0)
    db_pool_timeout_seconds: int = Field(default=5, gt=0)
    db_query_timeout_seconds: int = Field(default=3, gt=0)

    embedding_provider: Literal["gemini", "deterministic"] = "gemini"
    gemini_api_key: SecretStr | None = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_batch_size: int = Field(default=64, ge=1, le=100)
    embedding_max_retries: int = Field(default=3, ge=0, le=10)
    embedding_retry_base_delay: float = Field(default=0.5, ge=0.0)
    embedding_timeout_seconds: float = Field(default=30.0, gt=0.0)

    chunk_size: int = Field(default=256, ge=1)
    chunk_overlap: int = Field(default=32, ge=0)

    retrieval_top_k: int = Field(default=5, ge=1, le=50)
    retrieval_min_similarity: float = Field(default=0.55, ge=0.0, le=1.0)
    retrieval_dedup_threshold: float = Field(default=0.9, gt=0.0, le=1.0)
    retrieval_candidate_multiplier: int = Field(default=4, ge=1, le=20)

    gemini_llm_model: str = "gemini-3.5-flash-lite"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_retry_base_delay: float = Field(default=0.5, ge=0.0)
    llm_max_history_messages: int = Field(default=10, ge=0, le=50)
    llm_max_history_chars: int = Field(default=6000, ge=0, le=50000)

    @property
    def has_gemini_api_key(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.get_secret_value().strip())

    @model_validator(mode="after")
    def validate_chunk_settings(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be less than CHUNK_SIZE")
        return self

    @model_validator(mode="after")
    def validate_gemini_settings(self) -> "Settings":
        if (
            self.environment == "production"
            and self.embedding_provider == "gemini"
            and not self.has_gemini_api_key
        ):
            raise ValueError("GEMINI_API_KEY must be configured when using Gemini in production")
        return self

    @property
    def database_url(self) -> URL:
        return URL.create(
            drivername="postgresql+asyncpg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
