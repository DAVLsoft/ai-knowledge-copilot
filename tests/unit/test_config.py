from typing import Any

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def build_settings(**overrides: object) -> Settings:
    config: dict[str, Any] = {
        "jwt_secret_key": "x" * 32,
        "postgres_user": "test",
        "postgres_password": "test",
        "postgres_db": "test",
    }
    config.update(overrides)

    return Settings(_env_file=None, **config)


def test_production_requires_secure_refresh_cookie() -> None:
    with pytest.raises(ValidationError, match="Secure must be enabled"):
        build_settings(
            environment="production",
            auth_refresh_cookie_secure=False,
        )


def test_samesite_none_requires_secure_cookie() -> None:
    with pytest.raises(ValidationError, match="SameSite=None requires Secure=True"):
        build_settings(
            auth_refresh_cookie_samesite="none",
            auth_refresh_cookie_secure=False,
        )


def test_samesite_none_with_secure_cookie_is_valid() -> None:
    settings = build_settings(
        auth_refresh_cookie_samesite="none",
        auth_refresh_cookie_secure=True,
    )

    assert settings.auth_refresh_cookie_samesite == "none"
    assert settings.auth_refresh_cookie_secure is True


def test_refresh_cookie_max_age_defaults_to_refresh_token_expiration() -> None:
    settings = build_settings(jwt_refresh_token_expire_days=3)

    assert settings.refresh_cookie_max_age == 3 * 24 * 60 * 60


def test_custom_refresh_cookie_max_age_overrides_default() -> None:
    settings = build_settings(
        jwt_refresh_token_expire_days=7,
        auth_refresh_cookie_max_age=3600,
    )

    assert settings.refresh_cookie_max_age == 3600


def test_cors_wildcard_origin_is_rejected() -> None:
    with pytest.raises(ValidationError, match="explicit origins"):
        build_settings(backend_cors_origins=["*"])


def test_cors_explicit_origins_are_valid() -> None:
    settings = build_settings(backend_cors_origins=["https://app.example.com"])

    assert settings.backend_cors_origins == ["https://app.example.com"]


def test_gemini_is_default_and_required_in_production() -> None:
    default_settings = build_settings()
    assert default_settings.embedding_provider == "gemini"
    assert default_settings.has_gemini_api_key is False

    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        build_settings(environment="production", auth_refresh_cookie_secure=True)

    prod_settings = build_settings(
        environment="production",
        auth_refresh_cookie_secure=True,
        gemini_api_key="valid-gemini-token",
    )
    assert prod_settings.has_gemini_api_key is True


def test_document_lease_heartbeat_interval_defaults_to_60_seconds() -> None:
    settings = build_settings()

    assert settings.document_lease_heartbeat_interval_seconds == 60


def test_document_lease_heartbeat_interval_accepts_valid_value() -> None:
    settings = build_settings(
        document_pending_timeout_seconds=300,
        document_lease_heartbeat_interval_seconds=60,
    )

    assert settings.document_lease_heartbeat_interval_seconds == 60


@pytest.mark.parametrize("heartbeat_interval", [300, 360])
def test_document_lease_heartbeat_must_be_less_than_timeout(
    heartbeat_interval: int,
) -> None:
    with pytest.raises(ValidationError, match="must be less"):
        build_settings(
            document_pending_timeout_seconds=300,
            document_lease_heartbeat_interval_seconds=heartbeat_interval,
        )
