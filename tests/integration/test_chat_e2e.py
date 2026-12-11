from datetime import UTC, datetime, timedelta
from io import BytesIO
from typing import Any
from unittest.mock import Mock
from uuid import UUID

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.deps import get_ai_service
from app.core.config import settings
from app.main import app
from app.models.chat_message import WorkspaceChatMessage
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import EMBEDDING_DIMENSIONS, DocumentChunk
from app.models.user import User
from app.services import chat_rate_limit
from app.services.ai import (
    NO_RELEVANT_CONTEXT_ANSWER,
    AssembledPrompt,
    BatchedEmbeddingService,
    DeterministicEmbeddingProvider,
    LLMGenerationResult,
    PgVectorAIService,
)
from app.services.auth import create_auth_session
from tests.fakes.storage import FakeStorage
from tests.integration.factories import create_user, create_workspace

HANDBOOK = (
    "Employees receive twenty five paid vacation days per calendar year. "
    "Unused vacation days roll over until March."
)
PAYROLL = "Payroll budget salaries executives confidential."
VACATION_QUESTION = "How many paid vacation days do employees receive?"
ROLLOVER_QUESTION = "Do unused vacation days roll over?"
PAYROLL_QUESTION = "payroll budget salaries"


class ScriptedLLM:
    """LLM double that always cites chunk [1] and records every prompt it receives."""

    def __init__(self) -> None:
        self.prompts: list[AssembledPrompt] = []

    async def generate(self, prompt: AssembledPrompt) -> LLMGenerationResult:
        self.prompts.append(prompt)
        return LLMGenerationResult(
            answer=f"Based on {prompt.chunks[0].filename} [1].",
            cited_indices=[1],
            grounded=True,
        )


@pytest.fixture
def llm() -> ScriptedLLM:
    return ScriptedLLM()


@pytest.fixture
def rag_service(
    worker_session: async_sessionmaker[AsyncSession],
    llm: ScriptedLLM,
    monkeypatch: pytest.MonkeyPatch,
) -> PgVectorAIService:
    embedder = BatchedEmbeddingService(
        DeterministicEmbeddingProvider(dimensions=EMBEDDING_DIMENSIONS),
        dimensions=EMBEDDING_DIMENSIONS,
    )
    service = PgVectorAIService(
        session_factory=worker_session, embedder=embedder, llm=llm, min_similarity=0.3
    )
    app.dependency_overrides[get_ai_service] = lambda: service
    return service


async def _headers(db_session: AsyncSession, user: User) -> dict[str, str]:
    tokens = await create_auth_session(db_session, user)
    return {"Authorization": f"Bearer {tokens.access_token}"}


async def _create_chat(
    client: AsyncClient, headers: dict[str, str], workspace_id: UUID, **payload: str
) -> str:
    response = await client.post(
        f"/api/v1/workspaces/{workspace_id}/chats", headers=headers, json=payload
    )
    assert response.status_code == 201
    return str(response.json()["id"])


async def _upload(
    client: AsyncClient, headers: dict[str, str], workspace_id: UUID, filename: str, body: str
) -> str:
    response = await client.post(
        f"/api/v1/workspaces/{workspace_id}/documents",
        headers=headers,
        files={"file": (filename, BytesIO(body.encode("utf-8")), "text/plain")},
    )
    assert response.status_code == 201
    return str(response.json()["id"])


async def _ask(
    client: AsyncClient,
    headers: dict[str, str],
    workspace_id: UUID,
    chat_id: str,
    question: str,
) -> tuple[int, dict[str, Any]]:
    response = await client.post(
        f"/api/v1/workspaces/{workspace_id}/chat",
        headers=headers,
        json={"chat_id": chat_id, "question": question},
    )
    return response.status_code, response.json()


async def _document_status(db_session: AsyncSession, document_id: str) -> DocumentStatus:
    status = await db_session.scalar(
        select(Document.status).where(Document.id == UUID(document_id))
    )
    assert status is not None
    return status


async def test_upload_ingest_ask_returns_and_persists_citations_and_title(
    client: AsyncClient,
    db_session: AsyncSession,
    rag_service: PgVectorAIService,
    llm: ScriptedLLM,
) -> None:
    user = await create_user(db_session)
    headers = await _headers(db_session, user)
    workspace = await create_workspace(db_session, owner_id=user.id)
    chat_id = await _create_chat(client, headers, workspace.id)

    document_id = await _upload(client, headers, workspace.id, "handbook.txt", HANDBOOK)
    assert await _document_status(db_session, document_id) == DocumentStatus.PROCESSED
    chunk_count = await db_session.scalar(
        select(func.count())
        .select_from(DocumentChunk)
        .where(DocumentChunk.workspace_id == workspace.id)
    )
    assert chunk_count == 1

    messages_path = f"/api/v1/chats/{chat_id}/messages"
    response = await client.post(
        messages_path, headers=headers, json={"question": VACATION_QUESTION}
    )
    assert response.status_code == 200
    first = response.json()
    citations = first["citations"]
    assert isinstance(citations, list)
    assert len(citations) == 1
    assert citations[0]["document_id"] == document_id
    assert citations[0]["filename"] == "handbook.txt"
    assert citations[0]["chunk_index"] == 0
    assert citations[0]["score"] >= 0.3
    assert "[1]" in str(first["answer"])
    assert len(llm.prompts) == 1
    assert llm.prompts[0].workspace_id == workspace.id
    assert [chunk.document_id for chunk in llm.prompts[0].chunks] == [UUID(document_id)]

    history = await client.get(messages_path, headers=headers)
    assert [(m["role"], m["content"], m["sources"]) for m in history.json()] == [
        ("user", VACATION_QUESTION, []),
        ("assistant", first["answer"], citations),
    ]
    stored = (
        await db_session.scalars(
            select(WorkspaceChatMessage)
            .where(WorkspaceChatMessage.chat_id == UUID(chat_id))
            .order_by(WorkspaceChatMessage.id)
        )
    ).all()
    assert [message.sources for message in stored] == [[], citations]

    chats = await client.get(f"/api/v1/workspaces/{workspace.id}/chats", headers=headers)
    assert chats.json()[0]["title"] == VACATION_QUESTION

    status, second = await _ask(client, headers, workspace.id, chat_id, ROLLOVER_QUESTION)
    assert status == 200
    second_citations = second["citations"]
    assert isinstance(second_citations, list)
    assert len(second_citations) == 1
    assert {k: v for k, v in second_citations[0].items() if k != "score"} == {
        k: v for k, v in citations[0].items() if k != "score"
    }
    assert second_citations[0]["score"] >= 0.3
    assert [message.content for message in llm.prompts[1].history] == [
        VACATION_QUESTION,
        str(first["answer"]),
    ]
    chats = await client.get(f"/api/v1/workspaces/{workspace.id}/chats", headers=headers)
    assert chats.json()[0]["title"] == VACATION_QUESTION


async def test_custom_chat_title_is_not_overwritten_by_first_prompt(
    client: AsyncClient,
    db_session: AsyncSession,
    rag_service: PgVectorAIService,
) -> None:
    user = await create_user(db_session)
    headers = await _headers(db_session, user)
    workspace = await create_workspace(db_session, owner_id=user.id)
    chat_id = await _create_chat(client, headers, workspace.id, title="HR questions")

    status, _ = await _ask(client, headers, workspace.id, chat_id, VACATION_QUESTION)

    assert status == 200
    chats = await client.get(f"/api/v1/workspaces/{workspace.id}/chats", headers=headers)
    assert chats.json()[0]["title"] == "HR questions"


async def test_chat_is_workspace_scoped_and_isolated_between_users(
    client: AsyncClient,
    db_session: AsyncSession,
    rag_service: PgVectorAIService,
    llm: ScriptedLLM,
) -> None:
    alice = await create_user(db_session, email="alice@example.com", username="alice")
    bob = await create_user(db_session, email="bob@example.com", username="bob")
    alice_headers = await _headers(db_session, alice)
    bob_headers = await _headers(db_session, bob)
    alice_ws = await create_workspace(db_session, owner_id=alice.id, name="Alice")
    bob_ws = await create_workspace(db_session, owner_id=bob.id, name="Bob")
    alice_chat = await _create_chat(client, alice_headers, alice_ws.id)
    bob_chat = await _create_chat(client, bob_headers, bob_ws.id)
    await _upload(client, alice_headers, alice_ws.id, "handbook.txt", HANDBOOK)
    bob_document = await _upload(client, bob_headers, bob_ws.id, "payroll.txt", PAYROLL)

    prompts_before = len(llm.prompts)
    status, leaked = await _ask(client, alice_headers, alice_ws.id, alice_chat, PAYROLL_QUESTION)
    assert status == 200
    assert leaked == {"answer": NO_RELEVANT_CONTEXT_ANSWER, "citations": []}
    assert len(llm.prompts) == prompts_before

    alice_history = await client.get(
        f"/api/v1/workspaces/{alice_ws.id}/chat/history",
        headers=alice_headers,
        params={"chat_id": alice_chat},
    )
    assert [m["sources"] for m in alice_history.json()] == [[], []]

    status, own = await _ask(client, bob_headers, bob_ws.id, bob_chat, PAYROLL_QUESTION)
    assert status == 200
    assert [c["document_id"] for c in own["citations"]] == [bob_document]

    status, foreign_workspace = await _ask(
        client, alice_headers, bob_ws.id, alice_chat, PAYROLL_QUESTION
    )
    assert (status, foreign_workspace) == (404, {"detail": "Workspace not found"})
    status, foreign_chat = await _ask(client, alice_headers, alice_ws.id, bob_chat, "anything")
    assert (status, foreign_chat) == (404, {"detail": "Chat session not found"})
    status, wrong_workspace = await _ask(client, bob_headers, bob_ws.id, alice_chat, "anything")
    assert (status, wrong_workspace) == (404, {"detail": "Chat session not found"})
    denied_history = await client.get(
        f"/api/v1/workspaces/{bob_ws.id}/chat/history",
        headers=alice_headers,
        params={"chat_id": bob_chat},
    )
    assert denied_history.status_code == 404

    foreign_chunks = await db_session.scalars(
        select(DocumentChunk.workspace_id).where(DocumentChunk.document_id == UUID(bob_document))
    )
    assert set(foreign_chunks) == {bob_ws.id}


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "Guide?"},
        {"chat_id": "not-a-uuid", "question": "Guide?"},
    ],
    ids=["missing-chat-id", "invalid-chat-id"],
)
async def test_chat_rejects_invalid_chat_id_with_422(
    client: AsyncClient,
    db_session: AsyncSession,
    rag_service: PgVectorAIService,
    payload: dict[str, str],
) -> None:
    user = await create_user(db_session)
    headers = await _headers(db_session, user)
    workspace = await create_workspace(db_session, owner_id=user.id)

    response = await client.post(
        f"/api/v1/workspaces/{workspace.id}/chat", headers=headers, json=payload
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid request"


async def test_chat_limit_per_workspace_returns_409(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "max_chats_per_workspace", 2)
    user = await create_user(db_session)
    headers = await _headers(db_session, user)
    workspace = await create_workspace(db_session, owner_id=user.id)
    other_workspace = await create_workspace(db_session, owner_id=user.id, name="Other")
    workspace_id = workspace.id
    other_workspace_id = other_workspace.id

    await _create_chat(client, headers, workspace_id)
    await _create_chat(client, headers, workspace_id)
    rejected = await client.post(
        f"/api/v1/workspaces/{workspace_id}/chats", headers=headers, json={}
    )

    assert rejected.status_code == 409
    assert rejected.json() == {"detail": "Chat limit reached for this workspace"}
    await _create_chat(client, headers, other_workspace_id)


async def test_document_limit_per_workspace_returns_409_without_storing_file(
    client: AsyncClient,
    db_session: AsyncSession,
    rag_service: PgVectorAIService,
    fake_storage: FakeStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "max_documents_per_workspace", 2)
    user = await create_user(db_session)
    headers = await _headers(db_session, user)
    workspace = await create_workspace(db_session, owner_id=user.id)
    other_workspace = await create_workspace(db_session, owner_id=user.id, name="Other")
    workspace_id = workspace.id
    other_workspace_id = other_workspace.id

    failed = Document(
        workspace_id=workspace_id,
        filename="failed.txt",
        file_path="documents/failed.txt",
        status=DocumentStatus.FAILED,
    )
    pending = Document(
        workspace_id=workspace_id,
        filename="pending.txt",
        file_path="documents/pending.txt",
        status=DocumentStatus.PENDING,
    )
    db_session.add_all([failed, pending])
    await db_session.flush()
    failed_id = failed.id

    await _upload(client, headers, workspace_id, "handbook.txt", HANDBOOK)
    rejected = await client.post(
        f"/api/v1/workspaces/{workspace_id}/documents",
        headers=headers,
        files={"file": ("payroll.txt", BytesIO(PAYROLL.encode("utf-8")), "text/plain")},
    )

    assert rejected.status_code == 409
    assert rejected.json() == {"detail": "Document limit reached for this workspace"}
    stored_documents = await db_session.scalar(
        select(func.count()).select_from(Document).where(Document.workspace_id == workspace_id)
    )
    assert stored_documents == 3
    assert len(fake_storage.files) == 1

    rejected_retry = await client.post(f"/api/v1/documents/{failed_id}/retry", headers=headers)
    assert rejected_retry.status_code == 409
    assert rejected_retry.json() == {"detail": "Document limit reached for this workspace"}
    assert (
        await db_session.scalar(select(Document.status).where(Document.id == failed_id))
        == DocumentStatus.FAILED
    )
    await _upload(client, headers, other_workspace_id, "payroll.txt", PAYROLL)


async def test_chat_message_limit_returns_409_and_skips_llm(
    client: AsyncClient,
    db_session: AsyncSession,
    rag_service: PgVectorAIService,
    llm: ScriptedLLM,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "max_messages_per_chat", 4)
    user = await create_user(db_session)
    headers = await _headers(db_session, user)
    workspace = await create_workspace(db_session, owner_id=user.id)
    chat_id = await _create_chat(client, headers, workspace.id)
    fresh_chat_id = await _create_chat(client, headers, workspace.id)
    await _upload(client, headers, workspace.id, "handbook.txt", HANDBOOK)

    for question in (VACATION_QUESTION, ROLLOVER_QUESTION):
        status, _ = await _ask(client, headers, workspace.id, chat_id, question)
        assert status == 200

    status, rejected = await _ask(client, headers, workspace.id, chat_id, VACATION_QUESTION)

    assert (status, rejected) == (409, {"detail": "Message limit reached for this chat"})
    assert len(llm.prompts) == 2
    history = await client.get(
        f"/api/v1/workspaces/{workspace.id}/chat/history",
        headers=headers,
        params={"chat_id": chat_id},
    )
    assert len(history.json()) == 4
    status, _ = await _ask(client, headers, workspace.id, fresh_chat_id, VACATION_QUESTION)
    assert status == 200


async def test_chat_rate_limit_returns_429_per_user(
    client: AsyncClient,
    db_session: AsyncSession,
    rag_service: PgVectorAIService,
    llm: ScriptedLLM,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "chat_rate_limit_per_minute", 2)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    clock = Mock(wraps=datetime)
    clock.now.return_value = start
    monkeypatch.setattr(chat_rate_limit, "datetime", clock)
    alice = await create_user(db_session, email="alice@example.com", username="alice")
    bob = await create_user(db_session, email="bob@example.com", username="bob")
    alice_headers = await _headers(db_session, alice)
    bob_headers = await _headers(db_session, bob)
    alice_ws = await create_workspace(db_session, owner_id=alice.id, name="Alice")
    bob_ws = await create_workspace(db_session, owner_id=bob.id, name="Bob")
    alice_chat = await _create_chat(client, alice_headers, alice_ws.id)
    bob_chat = await _create_chat(client, bob_headers, bob_ws.id)
    await _upload(client, alice_headers, alice_ws.id, "handbook.txt", HANDBOOK)
    await _upload(client, bob_headers, bob_ws.id, "handbook.txt", HANDBOOK)

    status, _ = await _ask(client, alice_headers, alice_ws.id, alice_chat, VACATION_QUESTION)
    assert status == 200
    clock.now.return_value = start + timedelta(seconds=40)
    status, _ = await _ask(client, alice_headers, alice_ws.id, alice_chat, ROLLOVER_QUESTION)
    assert status == 200

    clock.now.return_value = start + timedelta(seconds=59, milliseconds=250)
    query_url = f"/api/v1/chats/{alice_chat}/messages"
    payload = {"question": VACATION_QUESTION}
    limited = await client.post(query_url, headers=alice_headers, json=payload)

    assert limited.status_code == 429
    assert limited.json() == {"detail": "Too many requests. Try again later."}
    assert limited.headers["Retry-After"] == "1"
    assert len(llm.prompts) == 2
    history = await client.get(query_url, headers=alice_headers)
    assert len(history.json()) == 4
    status, _ = await _ask(client, bob_headers, bob_ws.id, bob_chat, VACATION_QUESTION)
    assert status == 200

    clock.now.return_value = start + timedelta(minutes=1)
    assert (await client.post(query_url, headers=alice_headers, json=payload)).status_code == 200
    limited = await client.post(query_url, headers=alice_headers, json=payload)
    assert limited.status_code == 429
    assert limited.headers["Retry-After"] == "40"
