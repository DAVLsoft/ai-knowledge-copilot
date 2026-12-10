import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import bcrypt
import jwt
import pytest
from jwt.exceptions import InvalidTokenError
from pydantic import SecretStr

from app.api.v1.endpoints.auth import LoginForm
from app.core.config import settings
from app.core.security import (
    ALGORITHM,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


async def test_password_hash_roundtrip() -> None:
    hashed = await hash_password("S3cure-pass-123")

    assert hashed != "S3cure-pass-123"
    assert await verify_password("S3cure-pass-123", hashed)
    assert not await verify_password("other", hashed)


@pytest.mark.parametrize("password", ["x" * 72, "\U0001f512" * 18], ids=["ascii", "unicode"])
async def test_verify_password_accepts_exact_byte_limit(password: str) -> None:
    assert await verify_password(password, await hash_password(password))


@pytest.mark.parametrize("password", ["x" * 73, "\U0001f512" * 19], ids=["ascii", "unicode"])
async def test_verify_password_rejects_oversized_input_before_bcrypt(
    password: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpw = Mock()
    monkeypatch.setattr(bcrypt, "checkpw", checkpw)

    assert not await verify_password(password, "unused-hash")
    checkpw.assert_not_called()


async def test_verify_password_rejects_invalid_bcrypt_hash() -> None:
    assert not await verify_password("test-input", "invalid-hash")


def test_login_form_keeps_password_masked() -> None:
    form = LoginForm(username="testuser", password=SecretStr("test-input"))

    assert str(form.password) == "**********"
    assert "test-input" not in repr(form.password)
    assert form.password.get_secret_value() == "test-input"


def test_access_token_roundtrip() -> None:
    user_id = uuid.uuid4()
    session_id = uuid.uuid4()

    token = create_access_token(user_id, session_id)
    payload = decode_access_token(token)

    assert payload.user_id == user_id
    assert payload.session_id == session_id


def _encode(payload: dict[str, object]) -> str:
    return jwt.encode(payload, settings.jwt_secret_key.get_secret_value(), algorithm=ALGORITHM)


def test_expired_token_is_rejected() -> None:
    past = datetime.now(UTC) - timedelta(hours=1)
    token = _encode({"sub": str(uuid.uuid4()), "iat": past, "exp": past + timedelta(minutes=1)})

    with pytest.raises(InvalidTokenError):
        decode_access_token(token)


def test_token_with_bad_subject_is_rejected() -> None:
    now = datetime.now(UTC)
    token = _encode(
        {
            "sub": "not-a-uuid",
            "sid": str(uuid.uuid4()),
            "type": "access",
            "iat": now,
            "exp": now + timedelta(minutes=5),
        }
    )

    with pytest.raises(InvalidTokenError, match="Invalid token identifiers"):
        decode_access_token(token)


def test_token_signed_with_other_key_is_rejected() -> None:
    now = datetime.now(UTC)
    payload = {"sub": str(uuid.uuid4()), "iat": now, "exp": now + timedelta(minutes=5)}
    token = jwt.encode(payload, "x" * 32, algorithm=ALGORITHM)

    with pytest.raises(InvalidTokenError):
        decode_access_token(token)
