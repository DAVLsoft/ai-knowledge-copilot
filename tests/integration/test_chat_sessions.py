from uuid import UUID, uuid4

from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.chat_message import WorkspaceChatMessage
from app.services.auth import create_auth_session
from app.services.chat_session import derive_chat_title
from tests.integration.factories import create_user, create_workspace


async def test_chat_session_crud_with_ownership(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    owner = await create_user(db_session)
    visitor = await create_user(db_session, email="visitor@example.com", username="visitor")
    workspace = await create_workspace(db_session, owner_id=owner.id)
    owner_tokens = await create_auth_session(db_session, owner)
    visitor_tokens = await create_auth_session(db_session, visitor)
    headers = {"Authorization": f"Bearer {owner_tokens.access_token}"}
    outsider = {"Authorization": f"Bearer {visitor_tokens.access_token}"}
    base = f"/api/v1/workspaces/{workspace.id}"
    assert (await client.post(f"{base}/chats", headers=outsider, json={})).status_code == 404
    assert (await client.get(f"{base}/chats", headers=outsider)).status_code == 404

    missing = await client.post(f"{base}/chat", headers=headers, json={"question": "Guide?"})
    assert missing.status_code == 422
    unknown = await client.post(
        f"{base}/chat", headers=headers, json={"chat_id": str(uuid4()), "question": "Guide?"}
    )
    assert unknown.status_code == 404
    assert (await client.get(f"{base}/chats", headers=headers)).json() == []

    created = await client.post(f"{base}/chats", headers=headers, json={})
    assert created.status_code == 201
    chat_id = created.json()["id"]
    path = f"/api/v1/chats/{chat_id}"
    assert (await client.get(f"{base}/chats", headers=headers)).json() == [created.json()]

    for target, access in ((path, outsider), (f"/api/v1/chats/{uuid4()}", headers)):
        denied = await client.patch(target, headers=access, json={"title": "Denied"})
        assert denied.status_code == 404
        assert (await client.delete(target, headers=access)).status_code == 404
    assert (await client.patch(path, headers=headers, json={"title": "  "})).status_code == 422
    renamed = await client.patch(path, headers=headers, json={"title": "  Handbook  "})
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Handbook"

    asked = await client.post(
        f"{base}/chat", headers=headers, json={"chat_id": chat_id, "question": "First question"}
    )
    assert asked.status_code == 200
    assert (await client.get(f"{base}/chats", headers=headers)).json()[0]["title"] == "Handbook"
    messages = select(WorkspaceChatMessage.id).where(WorkspaceChatMessage.chat_id == UUID(chat_id))
    assert len((await db_session.scalars(messages)).all()) == 2
    assert (await client.delete(path, headers=headers)).status_code == 204
    assert (await client.get(f"{base}/chats", headers=headers)).json() == []
    assert (await db_session.scalars(messages)).all() == []


async def test_chat_sessions_autotitle_from_first_prompt_and_separate_messages(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    owner = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=owner.id)
    other_workspace = await create_workspace(db_session, owner_id=owner.id, name="Private")
    tokens = await create_auth_session(db_session, owner)
    headers = {"Authorization": f"Bearer {tokens.access_token}"}
    base = f"/api/v1/workspaces/{workspace.id}"
    first = (await client.post(f"{base}/chats", headers=headers, json={})).json()
    second = (await client.post(f"{base}/chats", headers=headers, json={})).json()
    assert first["title"] == second["title"] == "New chat"
    first_id, second_id = first["id"], second["id"]

    question = "  Where\n is the company handbook? " * 4
    response = await client.post(
        f"{base}/chat", headers=headers, json={"chat_id": first_id, "question": question}
    )
    assert response.status_code == 200
    chats = (await client.get(f"{base}/chats", headers=headers)).json()
    assert [(chat["id"], chat["title"]) for chat in chats] == [
        (first_id, derive_chat_title(question)),
        (second_id, "New chat"),
    ]
    assert len(derive_chat_title(question)) <= 60

    wrong_chat = await client.post(
        f"/api/v1/workspaces/{other_workspace.id}/chat",
        headers=headers,
        json={"chat_id": first_id, "question": "Wrong workspace"},
    )
    assert wrong_chat.status_code == 404
    for chat_id, prompt in ((first_id, "Follow-up"), (second_id, "A separate session")):
        response = await client.post(
            f"{base}/chat", headers=headers, json={"chat_id": chat_id, "question": prompt}
        )
        assert response.status_code == 200
    chats = (await client.get(f"{base}/chats", headers=headers)).json()
    assert [(chat["id"], chat["title"]) for chat in chats] == [
        (second_id, "A separate session"),
        (first_id, derive_chat_title(question)),
    ]
    assert (await client.delete(f"/api/v1/chats/{second_id}", headers=headers)).status_code == 204
    remaining = await db_session.scalars(
        select(WorkspaceChatMessage.chat_id).where(
            WorkspaceChatMessage.workspace_id == workspace.id
        )
    )
    assert list(remaining) == [UUID(first_id)] * 4
