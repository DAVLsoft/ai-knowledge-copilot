import hashlib
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

import bcrypt
import jwt
from jwt.exceptions import InvalidTokenError
from starlette.concurrency import run_in_threadpool

from app.core.config import settings

ALGORITHM = "HS256"
ACCESS_TOKEN_TYPE = "access"  # noqa: S105 -- JWT token type, not a password.


@dataclass(frozen=True)
class AccessTokenPayload:
    user_id: UUID
    session_id: UUID


async def hash_password(password: str) -> str:
    hashed = await run_in_threadpool(bcrypt.hashpw, password.encode("utf-8"), bcrypt.gensalt())
    return hashed.decode("ascii")


async def verify_password(password: str, hashed_password: str) -> bool:
    password_bytes = password.encode("utf-8")
    if len(password_bytes) > 72:
        return False

    try:
        return await run_in_threadpool(
            bcrypt.checkpw,
            password_bytes,
            hashed_password.encode("ascii"),
        )
    except ValueError:
        return False


def create_access_token(user_id: UUID, session_id: UUID) -> str:
    now = datetime.now(UTC)

    return jwt.encode(
        {
            "sub": str(user_id),
            "sid": str(session_id),
            "type": ACCESS_TOKEN_TYPE,
            "iat": now,
            "exp": now + timedelta(minutes=settings.jwt_access_token_expire_minutes),
        },
        settings.jwt_secret_key.get_secret_value(),
        algorithm=ALGORITHM,
    )


def decode_access_token(token: str) -> AccessTokenPayload:
    payload = jwt.decode(
        token,
        settings.jwt_secret_key.get_secret_value(),
        algorithms=[ALGORITHM],
        options={"require": ["sub", "sid", "type", "iat", "exp"]},
    )

    if payload["type"] != ACCESS_TOKEN_TYPE:
        raise InvalidTokenError("Invalid token type")

    try:
        return AccessTokenPayload(
            user_id=UUID(payload["sub"]),
            session_id=UUID(payload["sid"]),
        )
    except (ValueError, TypeError, AttributeError) as exc:
        raise InvalidTokenError("Invalid token identifiers") from exc


def create_refresh_token() -> str:
    return secrets.token_urlsafe(32)


def hash_refresh_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
