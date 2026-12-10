"""Integration tests for grounded LLM prompt assembly, citation mapping, and LLM error handling."""

import json
import math
import uuid
from collections.abc import Sequence

import httpx
import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.deps import get_ai_service
from app.main import app
from app.models.chat_message import ChatMessageRole, WorkspaceChatMessage
from app.models.chat_session import ChatSession
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import EMBEDDING_DIMENSIONS, DocumentChunk
from app.services.ai import (
    NO_RELEVANT_CONTEXT_ANSWER,
    STRICT_GROUNDING_SYSTEM_INSTRUCTION,
    AssembledPrompt,
    BatchedEmbeddingService,
    EmbeddingTaskType,
    GeminiLLMProvider,
    LLMGenerationResult,
    PgVectorAIService,
)
from app.services.auth import create_auth_session
from tests.integration.factories import create_user, create_workspace


class AxisQueryEmbeddingProvider:
    """Embeds every query as unit vector e0 so seeded chunk similarities are exact."""

    async def embed_batch(
        self,
        texts: Sequence[str],
        *,
        task_type: EmbeddingTaskType = EmbeddingTaskType.RETRIEVAL_DOCUMENT,
    ) -> list[list[float]]:
        _ = task_type
        vec = [0.0] * EMBEDDING_DIMENSIONS
        vec[0] = 1.0
        return [list(vec) for _ in texts]


class RecordingMockLLM:
    """Configurable mock `LLMProvider` recording every `AssembledPrompt` it receives."""

    def __init__(self, result: LLMGenerationResult) -> None:
        self.result = result
        self.prompts: list[AssembledPrompt] = []

    async def generate(self, prompt: AssembledPrompt) -> LLMGenerationResult:
        self.prompts.append(prompt)
        return self.result


_axis_seq = iter(range(1, 10**9))


def _vector_with_similarity(similarity: float) -> list[float]:
    axis = next(_axis_seq) % (EMBEDDING_DIMENSIONS - 1) + 1
    vec = [0.0] * EMBEDDING_DIMENSIONS
    vec[0] = similarity
    vec[axis] = math.sqrt(max(0.0, 1.0 - similarity * similarity))
    return vec


async def _seed_doc(
    session: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    filename: str,
    chunks: Sequence[tuple[str, float, int | None]],
) -> Document:
    doc = Document(
        workspace_id=workspace_id,
        filename=filename,
        file_path=f"seeded/{filename}",
        status=DocumentStatus.PROCESSED,
    )
    session.add(doc)
    await session.flush()
    session.add_all(
        DocumentChunk(
            workspace_id=workspace_id,
            document_id=doc.id,
            chunk_index=idx,
            content=content,
            metadata_json={"filename": filename, "page_number": page, "token_count": 10},
            embedding=_vector_with_similarity(sim),
        )
        for idx, (content, sim, page) in enumerate(chunks)
    )
    await session.commit()
    return doc


async def test_grounded_chat_prompt_bounds_history_isolates_workspace_and_filters_citations(
    client: AsyncClient,
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
) -> None:
    alice = await create_user(db_session, email="alice@example.com", username="alice")
    bob = await create_user(db_session, email="bob@example.com", username="bob")
    ws_alice = await create_workspace(db_session, owner_id=alice.id, name="Alice")
    ws_bob = await create_workspace(db_session, owner_id=bob.id, name="Bob")
    alice_chat = ChatSession(
        workspace_id=ws_alice.id,
        user_id=alice.id,
        title="Grounded chat test",
    )
    db_session.add(alice_chat)
    await db_session.flush()
    headers = {
        "Authorization": f"Bearer {(await create_auth_session(db_session, alice)).access_token}"
    }

    # Foreign workspace has a 0.99 match that must never appear in the assembled LLM prompt.
    await _seed_doc(
        db_session,
        workspace_id=ws_bob.id,
        filename="bob_secret.pdf",
        chunks=[("Top secret acquisition price is $50M.", 0.99, 1)],
    )
    doc_policy = await _seed_doc(
        db_session,
        workspace_id=ws_alice.id,
        filename="policy.pdf",
        chunks=[
            ("Full-time staff receive 25 paid vacation days annually.", 0.91, 3),
            ("Unused vacation days carry over until March 31.", 0.82, 4),
        ],
    )
    doc_notes = await _seed_doc(
        db_session,
        workspace_id=ws_alice.id,
        filename="notes.txt",
        chunks=[("Office kitchen stocks coffee and tea.", 0.62, None)],
    )

    # Seed 8 historical messages; service bounds prompt history to the most recent 4.
    db_session.add_all(
        WorkspaceChatMessage(
            workspace_id=ws_alice.id,
            chat_id=alice_chat.id,
            role=ChatMessageRole.USER if idx % 2 == 0 else ChatMessageRole.ASSISTANT,
            content=f"Turn {idx}",
            sources=[],
        )
        for idx in range(8)
    )
    await db_session.commit()

    # Mock LLM cites [2] and [1], duplicates [2], and fabricates [99] and [0] (not citing [3]).
    mock_llm = RecordingMockLLM(
        LLMGenerationResult(
            answer="Carry-over ends March 31 [2], out of 25 annual days [1, 99] [0].",
            cited_indices=[2, 99, 0, 2, 1],
            grounded=True,
        )
    )
    embedder = BatchedEmbeddingService(
        AxisQueryEmbeddingProvider(), dimensions=EMBEDDING_DIMENSIONS
    )
    app.dependency_overrides[get_ai_service] = lambda: PgVectorAIService(
        session_factory=worker_session,
        embedder=embedder,
        llm=mock_llm,
        top_k=5,
        min_similarity=0.55,
        max_history_messages=4,
        max_history_chars=500,
    )

    resp = await client.post(
        f"/api/v1/workspaces/{ws_alice.id}/chat",
        headers=headers,
        json={
            "chat_id": str(alice_chat.id),
            "question": "How do vacation days and carry-over work?",
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    # Verify prompt sent to LLM: strict rules, bounded history, workspace-isolated [1]..[3].
    assert len(mock_llm.prompts) == 1
    prompt = mock_llm.prompts[0]
    assert prompt.system_instruction == STRICT_GROUNDING_SYSTEM_INSTRUCTION
    assert [m.content for m in prompt.history] == ["Turn 4", "Turn 5", "Turn 6", "Turn 7"]
    assert len(prompt.chunks) == 3
    assert {c.workspace_id for c in prompt.chunks} == {ws_alice.id}
    assert "bob_secret.pdf" not in prompt.user_message
    assert "[1] (source: policy.pdf, page: 3, chunk: 0)" in prompt.context_block
    assert "[2] (source: policy.pdf, page: 4, chunk: 1)" in prompt.context_block
    assert "[3] (source: notes.txt, chunk: 0)" in prompt.context_block

    # Verify fabricated [99]/[0] and uncited [3] (`doc_notes`) were filtered out.
    assert body["answer"] == "Carry-over ends March 31 [2], out of 25 annual days [1]."
    citations = body["citations"]
    assert len(citations) == 2
    assert citations[0] == {
        "document_id": str(doc_policy.id),
        "filename": "policy.pdf",
        "chunk_index": 1,
        "page_number": 4,
        "snippet": "Unused vacation days carry over until March 31.",
        "score": pytest.approx(0.82, abs=1e-3),
    }
    assert citations[1] == {
        "document_id": str(doc_policy.id),
        "filename": "policy.pdf",
        "chunk_index": 0,
        "page_number": 3,
        "snippet": "Full-time staff receive 25 paid vacation days annually.",
        "score": pytest.approx(0.91, abs=1e-3),
    }
    assert all(c["document_id"] != str(doc_notes.id) for c in citations)

    # Verify persisted assistant turn stores the validated citations in `sources`.
    saved_assistant = (
        await db_session.scalars(
            select(WorkspaceChatMessage)
            .where(
                WorkspaceChatMessage.workspace_id == ws_alice.id,
                WorkspaceChatMessage.role == ChatMessageRole.ASSISTANT,
            )
            .order_by(WorkspaceChatMessage.id.desc())
            .limit(1)
        )
    ).one()
    assert len(saved_assistant.sources) == 2
    assert [s["chunk_index"] for s in saved_assistant.sources] == [1, 0]


async def test_no_relevant_context_skips_llm_and_ungrounded_llm_returns_empty_sources(
    client: AsyncClient,
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
) -> None:
    user = await create_user(db_session)
    ws_low = await create_workspace(db_session, owner_id=user.id, name="LowSim")
    ws_high = await create_workspace(db_session, owner_id=user.id, name="HighSim")
    low_chat = ChatSession(
        workspace_id=ws_low.id,
        user_id=user.id,
        title="Low similarity test",
    )
    high_chat = ChatSession(
        workspace_id=ws_high.id,
        user_id=user.id,
        title="High similarity test",
    )

    db_session.add_all([low_chat, high_chat])
    await db_session.flush()
    headers = {
        "Authorization": f"Bearer {(await create_auth_session(db_session, user)).access_token}"
    }

    await _seed_doc(
        db_session,
        workspace_id=ws_low.id,
        filename="unrelated.txt",
        chunks=[("Cafeteria lunch schedule.", 0.32, None)],
    )
    await _seed_doc(
        db_session,
        workspace_id=ws_high.id,
        filename="partial.txt",
        chunks=[("Deployment uses Docker containers.", 0.78, None)],
    )

    mock_llm = RecordingMockLLM(
        LLMGenerationResult(
            answer="The documents do not mention Kubernetes pricing.",
            cited_indices=[1],  # ignored because grounded=False
            grounded=False,
        )
    )
    embedder = BatchedEmbeddingService(
        AxisQueryEmbeddingProvider(), dimensions=EMBEDDING_DIMENSIONS
    )
    app.dependency_overrides[get_ai_service] = lambda: PgVectorAIService(
        session_factory=worker_session,
        embedder=embedder,
        llm=mock_llm,
        min_similarity=0.55,
    )

    # 1. Low-similarity workspace -> retrieval returns [], LLM is never invoked.
    low_resp = await client.post(
        f"/api/v1/workspaces/{ws_low.id}/chat",
        headers=headers,
        json={
            "chat_id": str(low_chat.id),
            "question": "What is our Kubernetes budget?",
        },
    )
    assert low_resp.status_code == 200
    assert low_resp.json() == {"answer": NO_RELEVANT_CONTEXT_ANSWER, "citations": []}
    assert mock_llm.prompts == []

    # 2. Chunks retrieved, but LLM reports grounded=False -> safe fallback with citations=[].
    ungrounded_resp = await client.post(
        f"/api/v1/workspaces/{ws_high.id}/chat",
        headers=headers,
        json={
            "chat_id": str(high_chat.id),
            "question": "What is our Kubernetes budget?",
        },
    )
    assert ungrounded_resp.status_code == 200
    assert ungrounded_resp.json() == {
        "answer": "The documents do not mention Kubernetes pricing.",
        "citations": [],
    }
    assert len(mock_llm.prompts) == 1


@pytest.mark.parametrize(
    ("outcome", "expected_status"),
    [
        ("timeout", 504),
        ("rate_limit", 429),
        ("bad_gateway", 502),
    ],
)
async def test_chat_api_maps_gemini_llm_failures_to_http_errors_without_saving_partial_turn(
    client: AsyncClient,
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
    outcome: str,
    expected_status: int,
) -> None:
    user = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=user.id)
    chat = ChatSession(
        workspace_id=workspace.id,
        user_id=user.id,
        title="Gemini error test",
    )
    db_session.add(chat)
    await db_session.flush()
    headers = {
        "Authorization": f"Bearer {(await create_auth_session(db_session, user)).access_token}"
    }
    await _seed_doc(
        db_session,
        workspace_id=workspace.id,
        filename="guide.txt",
        chunks=[("System architecture overview.", 0.88, None)],
    )

    def handler(_: httpx.Request) -> httpx.Response:
        if outcome == "timeout":
            raise httpx.ReadTimeout("Gemini timed out")
        if outcome == "rate_limit":
            return httpx.Response(429, json={"error": {"message": "Quota exceeded"}})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": json.dumps({"invalid": "schema"})}]}}
                ]
            },
        )

    embedder = BatchedEmbeddingService(
        AxisQueryEmbeddingProvider(), dimensions=EMBEDDING_DIMENSIONS
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
        gemini_llm = GeminiLLMProvider(
            api_key="test-gemini-key",
            max_retries=0,
            http_client=mock_http,
        )
        app.dependency_overrides[get_ai_service] = lambda: PgVectorAIService(
            session_factory=worker_session,
            embedder=embedder,
            llm=gemini_llm,
            min_similarity=0.55,
        )
        resp = await client.post(
            f"/api/v1/workspaces/{workspace.id}/chat",
            headers=headers,
            json={
                "chat_id": str(chat.id),
                "question": "Explain the architecture",
            },
        )

    assert resp.status_code == expected_status
    assert "detail" in resp.json()

    saved_messages = (
        await db_session.scalars(
            select(WorkspaceChatMessage).where(WorkspaceChatMessage.workspace_id == workspace.id)
        )
    ).all()
    assert saved_messages == []
