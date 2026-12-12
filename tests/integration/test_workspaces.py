import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.db.session import get_session
from app.main import create_app
from app.models.chat_message import ChatMessageRole, WorkspaceChatMessage
from app.models.chat_session import ChatSession
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import DocumentChunk
from app.models.workspace import Workspace
from app.services.ai import LLMTimeoutError, StubAIService
from app.services.auth import create_auth_session
from app.services.chat_session import create_chat_session
from tests.fakes.storage import FakeStorage
from tests.integration.factories import create_user, create_workspace


async def test_create_workspace_and_list_only_own_workspaces(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    owner = await create_user(db_session)
    other = await create_user(db_session, email="other@example.com", username="other")

    owner_tokens = await create_auth_session(db_session, owner)
    other_tokens = await create_auth_session(db_session, other)

    owner_headers = {"Authorization": f"Bearer {owner_tokens.access_token}"}
    other_headers = {"Authorization": f"Bearer {other_tokens.access_token}"}

    response = await client.post(
        "/api/v1/workspaces", headers=owner_headers, json={"name": "  Engineering  "}
    )
    assert response.status_code == 201
    workspace = response.json()
    assert workspace["name"] == "Engineering"
    assert workspace["owner_id"] == str(owner.id)

    own_list = await client.get("/api/v1/workspaces", headers=owner_headers)
    assert own_list.status_code == 200
    assert own_list.json() == {
        "items": [{**workspace, "documents_count": 0}],
        "total": 1,
        "limit": 50,
        "offset": 0,
    }

    other_list = await client.get("/api/v1/workspaces", headers=other_headers)
    assert other_list.status_code == 200
    assert other_list.json() == {"items": [], "total": 0, "limit": 50, "offset": 0}

    for offset in (1, 2**63):
        empty_page = await client.get(
            "/api/v1/workspaces", headers=owner_headers, params={"limit": 1, "offset": offset}
        )
        assert empty_page.status_code == 200
        assert empty_page.json() == {"items": [], "total": 1, "limit": 1, "offset": offset}


async def test_list_workspaces_includes_document_counts(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    owner = await create_user(db_session)
    other = await create_user(db_session, email="other@example.com", username="other")
    empty = await create_workspace(db_session, owner_id=owner.id, name="Empty")
    populated = await create_workspace(db_session, owner_id=owner.id, name="Reports")
    foreign = await create_workspace(db_session, owner_id=other.id, name="Foreign")
    db_session.add_all(
        [
            Document(
                workspace_id=workspace.id,
                filename=filename,
                file_path=f"documents/{filename}",
                status=status,
            )
            for workspace, filename, status in (
                (populated, "draft.txt", DocumentStatus.PENDING),
                (populated, "report.txt", DocumentStatus.PROCESSED),
                (foreign, "private.txt", DocumentStatus.FAILED),
            )
        ]
    )
    await db_session.commit()
    tokens = await create_auth_session(db_session, owner)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    response = await client.get("/api/v1/workspaces", headers=headers, params={"sort_by": "name"})

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 2
    assert [(item["id"], item["documents_count"]) for item in body["items"]] == [
        (str(empty.id), 0),
        (str(populated.id), 2),
    ]

    page = await client.get(
        "/api/v1/workspaces", headers=headers, params={"sort_by": "name", "limit": 1, "offset": 1}
    )

    assert page.status_code == 200
    assert page.json() == {"items": [body["items"][1]], "total": 2, "limit": 1, "offset": 1}


async def test_update_workspace(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    owner = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=owner.id)

    tokens = await create_auth_session(db_session, owner)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    response = await client.patch(
        f"/api/v1/workspaces/{workspace.id}",
        headers=headers,
        json={"name": "Updated workspace"},
    )

    assert response.status_code == 200
    assert response.json()["name"] == "Updated workspace"
    assert response.json()["id"] == str(workspace.id)

    await db_session.refresh(workspace)
    assert workspace.name == "Updated workspace"


async def test_update_workspace_from_another_user_returns_404(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    owner = await create_user(db_session)
    other = await create_user(
        db_session,
        email="other@example.com",
        username="other",
    )

    workspace = await create_workspace(db_session, owner_id=owner.id)

    tokens = await create_auth_session(db_session, other)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    response = await client.patch(
        f"/api/v1/workspaces/{workspace.id}",
        headers=headers,
        json={"name": "Unauthorized rename"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Workspace not found"

    await db_session.refresh(workspace)
    assert workspace.name != "Unauthorized rename"


async def test_delete_workspace_cleans_up_related_data(
    client: AsyncClient,
    db_session: AsyncSession,
    fake_storage: FakeStorage,
) -> None:
    owner = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=owner.id)

    document = Document(
        workspace_id=workspace.id,
        filename="report.txt",
        file_path="documents/report.txt",
        status=DocumentStatus.PROCESSED,
    )

    storage_key = document.file_path
    await fake_storage.save(storage_key, b"Test document")

    chat = ChatSession(workspace_id=workspace.id, user_id=owner.id, title="Reports")
    db_session.add(chat)
    await db_session.flush()

    message = WorkspaceChatMessage(
        workspace_id=workspace.id,
        chat_id=chat.id,
        role=ChatMessageRole.USER,
        content="Test message",
        sources=[],
    )

    db_session.add_all([document, message])
    await db_session.commit()

    document_id = document.id
    message_id = message.id
    workspace_id = workspace.id

    tokens = await create_auth_session(db_session, owner)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    response = await client.delete(
        f"/api/v1/workspaces/{workspace_id}",
        headers=headers,
    )

    assert response.status_code == 204

    assert not await fake_storage.exists(storage_key)

    assert await db_session.scalar(select(Workspace).where(Workspace.id == workspace_id)) is None

    assert await db_session.scalar(select(Document).where(Document.id == document_id)) is None

    assert (
        await db_session.scalar(
            select(WorkspaceChatMessage).where(WorkspaceChatMessage.id == message_id)
        )
        is None
    )


async def test_delete_workspace_cleans_up_multiple_related_records(
    client: AsyncClient,
    db_session: AsyncSession,
    fake_storage: FakeStorage,
) -> None:
    owner = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=owner.id)

    chat_session = await create_chat_session(
        db_session,
        workspace_id=workspace.id,
        user_id=owner.id,
    )

    db_session.add(chat_session)
    await db_session.flush()

    documents = [
        Document(
            workspace_id=workspace.id,
            filename=f"report_{index}.txt",
            file_path=f"documents/report_{index}.txt",
            status=DocumentStatus.PROCESSED,
        )
        for index in range(2)
    ]

    db_session.add_all(documents)
    await db_session.flush()

    chunks = [
        DocumentChunk(
            workspace_id=workspace.id,
            document_id=document.id,
            chunk_index=chunk_index,
            content=f"Chunk {chunk_index}",
            embedding=[0.1] * 768,
        )
        for document in documents
        for chunk_index in range(2)
    ]

    chat = ChatSession(workspace_id=workspace.id, user_id=owner.id, title="Reports")
    db_session.add(chat)
    await db_session.flush()

    messages = [
        WorkspaceChatMessage(
            workspace_id=workspace.id,
            chat_id=chat_session.id,
            role=ChatMessageRole.USER,
            content=f"Message {index}",
            sources=[],
        )
        for index in range(3)
    ]

    storage_keys = [document.file_path for document in documents]

    for storage_key in storage_keys:
        await fake_storage.save(storage_key, b"Test document")

    db_session.add_all([*chunks, *messages])
    await db_session.commit()

    workspace_id = workspace.id
    chat_session_id = chat_session.id

    tokens = await create_auth_session(db_session, owner)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    response = await client.delete(
        f"/api/v1/workspaces/{workspace_id}",
        headers=headers,
    )

    assert response.status_code == 204

    assert await db_session.scalar(select(Workspace).where(Workspace.id == workspace_id)) is None

    assert (
        await db_session.scalar(select(Document).where(Document.workspace_id == workspace_id))
        is None
    )

    assert (
        await db_session.scalar(
            select(DocumentChunk).where(DocumentChunk.workspace_id == workspace_id)
        )
        is None
    )

    assert (
        await db_session.scalar(select(ChatSession).where(ChatSession.id == chat_session_id))
        is None
    )

    assert (
        await db_session.scalar(
            select(WorkspaceChatMessage).where(WorkspaceChatMessage.workspace_id == workspace_id)
        )
        is None
    )

    for storage_key in storage_keys:
        assert not await fake_storage.exists(storage_key)


async def test_delete_workspace_from_another_user_returns_404(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    owner = await create_user(db_session)
    other = await create_user(
        db_session,
        email="other@example.com",
        username="other",
    )

    workspace = await create_workspace(db_session, owner_id=owner.id)

    tokens = await create_auth_session(db_session, other)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    response = await client.delete(
        f"/api/v1/workspaces/{workspace.id}",
        headers=headers,
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Workspace not found"

    assert await db_session.get(Workspace, workspace.id) is not None


async def test_workspace_names_are_unique_per_owner(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    owner = await create_user(db_session)
    other = await create_user(db_session, email="other@example.com", username="other")
    owner_tokens = await create_auth_session(db_session, owner)
    other_tokens = await create_auth_session(db_session, other)
    owner_headers = {"Authorization": f"Bearer {owner_tokens.access_token}"}
    other_headers = {"Authorization": f"Bearer {other_tokens.access_token}"}
    path = "/api/v1/workspaces"

    first = await client.post(path, headers=owner_headers, json={"name": "Engineering"})
    assert first.status_code == 201
    assert first.json()["owner_id"] == str(owner.id)

    duplicate = await client.post(path, headers=owner_headers, json={"name": "  Engineering  "})
    assert duplicate.status_code == 409
    assert duplicate.json() == {"detail": "A workspace with this name already exists"}

    same_name = await client.post(path, headers=other_headers, json={"name": "Engineering"})
    assert same_name.status_code == 201
    assert same_name.json()["owner_id"] == str(other.id)
    assert same_name.json()["id"] != first.json()["id"]

    own_workspaces = await client.get(path, headers=owner_headers)
    assert own_workspaces.status_code == 200
    assert own_workspaces.json() == {
        "items": [{**first.json(), "documents_count": 0}],
        "total": 1,
        "limit": 50,
        "offset": 0,
    }


async def test_create_workspace_documents_conflict(client: AsyncClient) -> None:
    response = await client.get("/api/v1/openapi.json")
    assert response.status_code == 200
    responses = response.json()["paths"]["/api/v1/workspaces"]["post"]["responses"]
    assert "409" in responses


@pytest.mark.parametrize("method", ["GET", "POST"])
async def test_workspace_endpoints_require_authentication(client: AsyncClient, method: str) -> None:
    response = await client.request(method, "/api/v1/workspaces", json={"name": "Engineering"})
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


async def test_workspace_search_and_sort_apply_before_pagination(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    owner = await create_user(db_session)
    other = await create_user(db_session, email="other@example.com", username="other")
    db_session.add_all(
        [
            Workspace(name="Eng_Zeta", owner_id=owner.id),
            Workspace(name="Eng_Alpha", owner_id=owner.id),
            Workspace(name="EngXHidden", owner_id=owner.id),
            Workspace(name="Eng_Foreign", owner_id=other.id),
        ]
    )
    await db_session.commit()
    tokens = await create_auth_session(db_session, owner)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    for direction, expected in (("asc", "Eng_Alpha"), ("desc", "Eng_Zeta")):
        response = await client.get(
            "/api/v1/workspaces",
            headers=headers,
            params={"search": "  eNG_  ", "sort_by": "name", "sort_order": direction, "limit": 1},
        )

        assert response.status_code == 200
        page = response.json()
        assert [item["name"] for item in page["items"]] == [expected]
        assert (page["total"], page["limit"], page["offset"]) == (2, 1, 0)


async def test_workspace_list_rejects_invalid_query_parameters(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    owner = await create_user(db_session)
    tokens = await create_auth_session(db_session, owner)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    for params in (
        {"sort_by": "filename"},
        {"sort_order": "up"},
        {"limit": 0},
        {"limit": 101},
        {"offset": -1},
    ):
        response = await client.get("/api/v1/workspaces", headers=headers, params=params)
        assert response.status_code == 422


@pytest.mark.parametrize("payload", [{"name": "   "}, {"name": "Docs", "owner_id": "ignored"}])
async def test_create_workspace_rejects_invalid_body(
    client: AsyncClient, db_session: AsyncSession, payload: dict[str, str]
) -> None:
    owner = await create_user(db_session)
    tokens = await create_auth_session(db_session, owner)

    response = await client.post(
        "/api/v1/workspaces",
        headers={"Authorization": f"Bearer {tokens.access_token}"},
        json=payload,
    )
    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid request"


async def test_chat_switches_between_owned_workspaces_and_rejects_foreign_workspace(
    client: AsyncClient, db_session: AsyncSession, fake_ai: StubAIService, tmp_path: Path
) -> None:
    owner = await create_user(db_session)
    other = await create_user(db_session, email="other@example.com", username="other")

    tokens = await create_auth_session(db_session, owner)

    first = Workspace(name="Engineering", owner_id=owner.id)
    second = Workspace(name="HR", owner_id=owner.id)
    foreign = Workspace(name="Private", owner_id=other.id)
    db_session.add_all([first, second, foreign])
    await db_session.flush()
    first_chat = ChatSession(workspace_id=first.id, user_id=owner.id, title="Engineering")
    second_chat = ChatSession(workspace_id=second.id, user_id=owner.id, title="HR")
    db_session.add_all([first_chat, second_chat])
    await db_session.commit()

    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    source_id = uuid4()
    source = tmp_path / "guide.txt"
    source_text = "The guide is on the intranet."
    source.write_text(source_text, encoding="utf-8")
    await fake_ai.ingest_document(
        document_id=source_id, workspace_id=first.id, file_path=source, filename=source.name
    )

    first_response = await client.post(
        f"/api/v1/workspaces/{first.id}/chat",
        headers=headers,
        json={"chat_id": str(first_chat.id), "question": "  guide  "},
    )
    assert first_response.status_code == 200
    first_body = first_response.json()
    assert source.name in first_body["answer"]
    assert first_body["citations"] == [
        {
            "document_id": str(source_id),
            "filename": source.name,
            "chunk_index": 0,
            "page_number": None,
            "snippet": source_text,
            "score": 1.0,
        }
    ]

    second_response = await client.post(
        f"/api/v1/workspaces/{second.id}/chat",
        headers=headers,
        json={"chat_id": str(second_chat.id), "question": "guide"},
    )
    assert second_response.status_code == 200
    assert second_response.json()["citations"] == []

    for workspace_id in (foreign.id, uuid4()):
        response = await client.post(
            f"/api/v1/workspaces/{workspace_id}/chat",
            headers=headers,
            json={"chat_id": str(first_chat.id), "question": "Guide?"},
        )
        assert response.status_code == 404
        assert response.json() == {"detail": "Workspace not found"}

    assert fake_ai.queries == [(first.id, "guide"), (second.id, "guide")]


async def test_chat_rejects_unauthenticated_and_invalid_requests(
    client: AsyncClient, db_session: AsyncSession, fake_ai: StubAIService
) -> None:
    owner = await create_user(db_session)
    tokens = await create_auth_session(db_session, owner)

    headers = {"Authorization": f"Bearer {tokens.access_token}"}
    path = f"/api/v1/workspaces/{uuid4()}/chat"

    unauthenticated = await client.post(path, json={"chat_id": str(uuid4()), "question": "Guide?"})
    assert unauthenticated.status_code == 401

    invalid = await client.post(
        path, headers=headers, json={"chat_id": str(uuid4()), "question": "   "}
    )
    assert invalid.status_code == 422
    missing_chat_id = await client.post(path, headers=headers, json={"question": "Guide?"})
    assert missing_chat_id.status_code == 422
    assert fake_ai.queries == []


async def test_owned_workspace_chat_returns_504_when_ai_times_out(
    client: AsyncClient, db_session: AsyncSession, fake_ai: StubAIService
) -> None:
    owner = await create_user(db_session)
    tokens = await create_auth_session(db_session, owner)

    workspace = Workspace(name="Engineering", owner_id=owner.id)
    db_session.add(workspace)
    await db_session.flush()
    chat = ChatSession(workspace_id=workspace.id, user_id=owner.id, title="Engineering")
    db_session.add(chat)
    await db_session.commit()

    fake_ai.failure = LLMTimeoutError()

    response = await client.post(
        f"/api/v1/workspaces/{workspace.id}/chat",
        headers={"Authorization": f"Bearer {tokens.access_token}"},
        json={"chat_id": str(chat.id), "question": "Guide?"},
    )
    assert response.status_code == 504
    assert response.json() == {"detail": "The AI model did not respond in time"}


async def test_list_workspaces_search_pagination_and_sorting(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    owner = await create_user(db_session)

    workspaces = [
        Workspace(name="Alpha", owner_id=owner.id),
        Workspace(name="Alpine", owner_id=owner.id),
        Workspace(name="Beta", owner_id=owner.id),
        Workspace(name="Gamma", owner_id=owner.id),
    ]

    db_session.add_all(workspaces)
    await db_session.commit()

    tokens = await create_auth_session(db_session, owner)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    response = await client.get(
        "/api/v1/workspaces",
        headers=headers,
        params={
            "search": "Al",
            "sort_by": "name",
            "sort_order": "asc",
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["total"] == 2
    assert data["limit"] == 50
    assert data["offset"] == 0
    assert [item["name"] for item in data["items"]] == [
        "Alpha",
        "Alpine",
    ]

    response = await client.get(
        "/api/v1/workspaces",
        headers=headers,
        params={
            "limit": 2,
            "offset": 0,
            "sort_by": "name",
            "sort_order": "asc",
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["total"] == 4
    assert data["limit"] == 2
    assert data["offset"] == 0
    assert [item["name"] for item in data["items"]] == [
        "Alpha",
        "Alpine",
    ]

    response = await client.get(
        "/api/v1/workspaces",
        headers=headers,
        params={
            "limit": 2,
            "offset": 2,
            "sort_by": "name",
            "sort_order": "asc",
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["total"] == 4
    assert data["limit"] == 2
    assert data["offset"] == 2
    assert [item["name"] for item in data["items"]] == [
        "Beta",
        "Gamma",
    ]

    response = await client.get(
        "/api/v1/workspaces",
        headers=headers,
        params={
            "sort_by": "name",
            "sort_order": "desc",
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["total"] == 4
    assert data["limit"] == 50
    assert data["offset"] == 0
    assert [item["name"] for item in data["items"]] == [
        "Gamma",
        "Beta",
        "Alpine",
        "Alpha",
    ]


async def test_list_workspaces_search_respects_ownership(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    owner = await create_user(db_session)
    other = await create_user(
        db_session,
        email="other@example.com",
        username="other",
    )

    db_session.add_all(
        [
            Workspace(name="Engineering", owner_id=owner.id),
            Workspace(name="Engineering Private", owner_id=other.id),
        ]
    )
    await db_session.commit()

    tokens = await create_auth_session(db_session, owner)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    response = await client.get(
        "/api/v1/workspaces",
        headers=headers,
        params={"search": "Engineering"},
    )

    assert response.status_code == 200
    data = response.json()

    assert data["total"] == 1
    assert len(data["items"]) == 1
    assert data["items"][0]["name"] == "Engineering"
    assert data["items"][0]["owner_id"] == str(owner.id)


@pytest.mark.parametrize(
    "params",
    [
        {"offset": -1},
        {"limit": 0},
        {"limit": 101},
        {"sort_by": "owner_id"},
        {"sort_order": "invalid"},
        {"search": "a" * 256},
    ],
)
async def test_list_workspaces_rejects_invalid_query_params(
    client: AsyncClient,
    db_session: AsyncSession,
    params: dict[str, str],
) -> None:
    owner = await create_user(db_session)

    tokens = await create_auth_session(db_session, owner)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    response = await client.get(
        "/api/v1/workspaces",
        headers=headers,
        params=params,
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid request"


async def test_update_workspace_duplicate_name_returns_409(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    owner = await create_user(db_session)

    first = Workspace(name="Engineering", owner_id=owner.id)
    second = Workspace(name="Marketing", owner_id=owner.id)

    db_session.add_all([first, second])
    await db_session.commit()

    tokens = await create_auth_session(db_session, owner)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    response = await client.patch(
        f"/api/v1/workspaces/{second.id}",
        headers=headers,
        json={"name": "Engineering"},
    )

    assert response.status_code == 409
    assert response.json() == {"detail": "A workspace with this name already exists"}

    await db_session.refresh(first)
    await db_session.refresh(second)

    assert first.name == "Engineering"
    assert second.name == "Marketing"


async def test_create_workspace_within_quota(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.services.workspace.settings.workspace_max_per_user",
        10,
    )

    owner = await create_user(db_session)

    for index in range(9):
        await create_workspace(
            db_session,
            owner_id=owner.id,
            name=f"Workspace {index}",
        )

    tokens = await create_auth_session(db_session, owner)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    response = await client.post(
        "/api/v1/workspaces",
        headers=headers,
        json={"name": "Workspace 10"},
    )

    assert response.status_code == 201
    assert response.json()["name"] == "Workspace 10"
    assert response.json()["owner_id"] == str(owner.id)

    workspaces = await db_session.scalars(select(Workspace).where(Workspace.owner_id == owner.id))

    assert len(workspaces.all()) == 10


async def test_create_workspace_exceeds_quota(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.services.workspace.settings.workspace_max_per_user",
        10,
    )
    owner = await create_user(db_session)
    owner_id = owner.id

    for index in range(10):
        await create_workspace(
            db_session,
            owner_id=owner_id,
            name=f"Workspace {index}",
        )

    tokens = await create_auth_session(db_session, owner)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    response = await client.post(
        "/api/v1/workspaces",
        headers=headers,
        json={"name": "Workspace 11"},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "Workspace limit reached"

    workspaces = await db_session.scalars(select(Workspace).where(Workspace.owner_id == owner_id))

    assert len(workspaces.all()) == 10


async def test_workspace_quota_is_per_user(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user_a = await create_user(
        db_session,
        email="user_a@example.com",
        username="user_a",
    )
    user_a_id = user_a.id

    user_b = await create_user(
        db_session,
        email="user_b@example.com",
        username="user_b",
    )
    user_b_id = user_b.id

    for index in range(3):
        await create_workspace(
            db_session,
            owner_id=user_a_id,
            name=f"User A Workspace {index}",
        )

    for index in range(2):
        await create_workspace(
            db_session,
            owner_id=user_b_id,
            name=f"User B Workspace {index}",
        )

    tokens = await create_auth_session(db_session, user_b)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    response = await client.post(
        "/api/v1/workspaces",
        headers=headers,
        json={"name": "User B Workspace 10"},
    )

    assert response.status_code == 201

    user_a_workspaces = await db_session.scalars(
        select(Workspace).where(Workspace.owner_id == user_a_id)
    )
    user_b_workspaces = await db_session.scalars(
        select(Workspace).where(Workspace.owner_id == user_b_id)
    )

    assert len(user_a_workspaces.all()) == 3
    assert len(user_b_workspaces.all()) == 3


async def test_delete_workspace_commit_error_restores_files(
    client: AsyncClient,
    db_session: AsyncSession,
    fake_storage: FakeStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=owner.id)

    file_contents = {
        "documents/report.txt": b"First document",
        "documents/notes.txt": b"Second document",
    }

    documents = [
        Document(
            workspace_id=workspace.id,
            filename="report.txt",
            file_path="documents/report.txt",
            status=DocumentStatus.PROCESSED,
        ),
        Document(
            workspace_id=workspace.id,
            filename="notes.txt",
            file_path="documents/notes.txt",
            status=DocumentStatus.PROCESSED,
        ),
    ]

    db_session.add_all(documents)

    for key, content in file_contents.items():
        await fake_storage.save(key, content)

    await db_session.commit()

    workspace_id = workspace.id
    document_ids = [document.id for document in documents]

    tokens = await create_auth_session(db_session, owner)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}

    rollback_mock = AsyncMock(wraps=db_session.rollback)
    monkeypatch.setattr(db_session, "rollback", rollback_mock)

    async def failing_commit() -> None:
        raise RuntimeError("Database commit failed")

    monkeypatch.setattr(db_session, "commit", failing_commit)

    with pytest.raises(RuntimeError, match="Database commit failed"):
        await client.delete(
            f"/api/v1/workspaces/{workspace_id}",
            headers=headers,
        )

    rollback_mock.assert_awaited_once()

    assert await db_session.get(Workspace, workspace_id) is not None

    for document_id in document_ids:
        assert await db_session.get(Document, document_id) is not None

    for key, content in file_contents.items():
        assert await fake_storage.exists(key)
        assert await fake_storage.read(key) == content


async def test_concurrent_workspace_creation_respects_quota(
    engine: AsyncEngine,
) -> None:
    session_factory = async_sessionmaker(
        engine,
        expire_on_commit=False,
        autoflush=False,
    )

    async with session_factory() as session:
        owner = await create_user(session)
        owner_id = owner.id

        for index in range(2):
            await create_workspace(
                session,
                owner_id=owner_id,
                name=f"Workspace {index}",
            )

        tokens = await create_auth_session(session, owner)
        access_token = tokens.access_token

    app_a = create_app()
    app_b = create_app()

    async def override_session() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    app_a.dependency_overrides[get_session] = override_session
    app_b.dependency_overrides[get_session] = override_session

    headers = {"Authorization": f"Bearer {access_token}"}

    start_event = asyncio.Event()
    ready_count = 0
    lock = asyncio.Lock()

    async def create_workspace_request(
        client: AsyncClient,
        name: str,
    ) -> int:
        nonlocal ready_count

        async with lock:
            ready_count += 1
            if ready_count == 2:
                start_event.set()

        await start_event.wait()

        response = await client.post(
            "/api/v1/workspaces",
            headers=headers,
            json={"name": name},
        )

        return response.status_code

    async with (
        AsyncClient(
            transport=ASGITransport(app=app_a),
            base_url="http://test",
        ) as client_a,
        AsyncClient(
            transport=ASGITransport(app=app_b),
            base_url="http://test",
        ) as client_b,
    ):
        results = await asyncio.gather(
            create_workspace_request(client_a, "Concurrent Workspace A"),
            create_workspace_request(client_b, "Concurrent Workspace B"),
        )

    assert sorted(results) == [201, 409]

    async with session_factory() as session:
        workspace_count = await session.scalar(
            select(func.count()).select_from(Workspace).where(Workspace.owner_id == owner_id)
        )

    assert workspace_count == 3
