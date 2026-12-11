import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from app.core.config import settings
from app.core.errors import ChatQuotaExceededError, DocumentQuotaExceededError
from app.services import chat_history as chat_history_service
from app.services import chat_session as chat_session_service
from app.services.chat_session import DEFAULT_CHAT_TITLE, derive_chat_title
from app.services.document import ensure_document_quota
from tests.unit.test_config import build_settings


def _session(*, scalar: int) -> MagicMock:
    session = MagicMock()
    session.execute = AsyncMock()
    session.scalar = AsyncMock(return_value=scalar)
    session.rollback = AsyncMock()
    session.commit = AsyncMock()
    return session


def test_derive_chat_title_collapses_whitespace_and_truncates() -> None:
    assert derive_chat_title("  Where\n is   the handbook?  ") == "Where is the handbook?"
    assert derive_chat_title("x" * 60) == "x" * 60
    assert derive_chat_title("   \n\t ") == DEFAULT_CHAT_TITLE

    long_title = derive_chat_title("word " * 40)
    assert len(long_title) <= 60
    assert long_title.endswith("…")
    assert not long_title.removesuffix("…").endswith(" ")
    assert derive_chat_title("abcdefghij", max_length=5) == "abcd…"


async def test_ensure_document_quota_rejects_full_workspace_and_rolls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "max_documents_per_workspace", 2)

    full = _session(scalar=2)
    with pytest.raises(DocumentQuotaExceededError, match="Document limit reached"):
        await ensure_document_quota(full, uuid.uuid4())
    full.rollback.assert_awaited_once()

    room = _session(scalar=1)
    await ensure_document_quota(room, uuid.uuid4())
    room.rollback.assert_not_awaited()

    empty = _session(scalar=0)
    empty.scalar.return_value = None
    await ensure_document_quota(empty, uuid.uuid4())


async def test_create_chat_session_rejects_full_workspace_and_rolls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "max_chats_per_workspace", 1)
    session = _session(scalar=1)

    with pytest.raises(ChatQuotaExceededError, match="Chat limit reached"):
        await chat_session_service.create_chat_session(
            session, workspace_id=uuid.uuid4(), user_id=uuid.uuid4()
        )

    session.rollback.assert_awaited_once()
    session.commit.assert_not_awaited()


async def test_ensure_chat_capacity_reserves_room_for_a_full_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "max_messages_per_chat", 4)

    assert (
        await chat_history_service.ensure_chat_capacity(_session(scalar=2), chat_id=uuid.uuid4())
        == 2
    )
    assert (
        await chat_history_service.ensure_chat_capacity(_session(scalar=0), chat_id=uuid.uuid4())
        == 0
    )

    with pytest.raises(ChatQuotaExceededError, match="Message limit reached"):
        await chat_history_service.ensure_chat_capacity(_session(scalar=3), chat_id=uuid.uuid4())

    missing_count = _session(scalar=0)
    missing_count.scalar.return_value = None
    assert await chat_history_service.ensure_chat_capacity(missing_count, chat_id=uuid.uuid4()) == 0


def test_limit_settings_defaults_and_validation() -> None:
    cfg = build_settings()
    assert cfg.chunk_size == 256
    assert cfg.chunk_overlap == 32
    assert cfg.max_documents_per_workspace == 10
    assert cfg.max_chats_per_workspace == 10
    assert cfg.max_messages_per_chat == 200
    assert cfg.chat_rate_limit_per_minute == 15

    for field, value in [
        ("chunk_size", 0),
        ("chunk_overlap", -1),
        ("max_documents_per_workspace", 0),
        ("max_chats_per_workspace", 0),
        ("max_messages_per_chat", 1),
        ("chat_rate_limit_per_minute", 0),
    ]:
        with pytest.raises(ValidationError):
            build_settings(**{field: value})

    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        build_settings(chunk_size=32, chunk_overlap=32)


@pytest.mark.parametrize(
    "field",
    [
        "max_documents_per_workspace",
        "max_chats_per_workspace",
        "max_messages_per_chat",
        "chat_rate_limit_per_minute",
    ],
)
def test_quota_settings_are_read_from_environment(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    monkeypatch.setenv(field.upper(), "12")
    assert getattr(build_settings(), field) == 12
