"""Semantic search over pgvector: strict workspace isolation, top-k, threshold and dedup."""

import math
import uuid
from collections.abc import Sequence
from pathlib import Path

import pytest
from httpx import AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.deps import get_ai_service, get_embedding_service
from app.core.config import settings
from app.main import app
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import EMBEDDING_DIMENSIONS, DocumentChunk
from app.services.ai import (
    BatchedEmbeddingService,
    ChatMessage,
    ChatRole,
    DeterministicEmbeddingProvider,
    EmbeddingTaskType,
    PgVectorAIService,
    RecursiveTextChunker,
    WorkspaceRetriever,
)
from app.services.ai.service import NO_RELEVANT_CONTEXT_ANSWER
from app.services.auth import create_auth_session
from app.services.chat_session import create_chat_session
from tests.integration.factories import create_user, create_workspace


class QueryAxisEmbeddingProvider:
    """Embeds every query as the unit vector e0, so seeded chunk similarities are exact."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], EmbeddingTaskType]] = []

    async def embed_batch(
        self,
        texts: Sequence[str],
        *,
        task_type: EmbeddingTaskType = EmbeddingTaskType.RETRIEVAL_DOCUMENT,
    ) -> list[list[float]]:
        self.calls.append((list(texts), task_type))
        return [_vector_with_similarity(1.0, axis=1) for _ in texts]


def _vector_with_similarity(similarity: float, *, axis: int) -> list[float]:
    """Unit vector whose cosine similarity to e0 is exactly `similarity`."""
    vec = [0.0] * EMBEDDING_DIMENSIONS
    vec[0] = similarity
    vec[axis] = math.sqrt(max(0.0, 1.0 - similarity * similarity))
    return vec


_axis_counter = iter(range(1, 10**9))


async def _seed_document(
    session: AsyncSession,
    *,
    workspace_id: uuid.UUID,
    filename: str,
    chunks: Sequence[tuple[str, float]],
    status: DocumentStatus = DocumentStatus.PROCESSED,
) -> Document:
    """Insert a document whose chunks have exact, controlled similarity to any query."""
    doc = Document(
        workspace_id=workspace_id,
        filename=filename,
        file_path=f"seeded/{filename}",
        status=status,
    )
    session.add(doc)
    await session.flush()
    session.add_all(
        DocumentChunk(
            workspace_id=workspace_id,
            document_id=doc.id,
            chunk_index=idx,
            content=content,
            metadata_json={"filename": filename, "page_number": None, "token_count": 1},
            embedding=_vector_with_similarity(
                similarity, axis=next(_axis_counter) % (EMBEDDING_DIMENSIONS - 1) + 1
            ),
        )
        for idx, (content, similarity) in enumerate(chunks)
    )
    await session.commit()
    return doc


def _service(
    worker_session: async_sessionmaker[AsyncSession],
    provider: QueryAxisEmbeddingProvider | DeterministicEmbeddingProvider | None = None,
    *,
    top_k: int = 5,
    min_similarity: float = 0.55,
    dedup_threshold: float = 0.9,
) -> PgVectorAIService:
    embedder = BatchedEmbeddingService(
        provider or QueryAxisEmbeddingProvider(), dimensions=EMBEDDING_DIMENSIONS
    )
    return PgVectorAIService(
        session_factory=worker_session,
        embedder=embedder,
        chunker=RecursiveTextChunker(chunk_size=64, chunk_overlap=8),
        top_k=top_k,
        min_similarity=min_similarity,
        dedup_threshold=dedup_threshold,
    )


async def test_workspace_filter_applies_before_ranking_so_closer_foreign_chunks_never_leak(
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
) -> None:
    owner = await create_user(db_session)
    stranger = await create_user(db_session, email="other@example.com", username="other")
    ws_target = await create_workspace(db_session, owner_id=owner.id, name="Target")
    ws_sibling = await create_workspace(db_session, owner_id=owner.id, name="Sibling")
    ws_foreign = await create_workspace(db_session, owner_id=stranger.id, name="Foreign")

    # Other workspaces hold MANY chunks that are far closer to the query than the target's.
    await _seed_document(
        db_session,
        workspace_id=ws_foreign.id,
        filename="foreign.txt",
        chunks=[(f"foreign secret number {i}", 0.99) for i in range(40)],
    )
    await _seed_document(
        db_session,
        workspace_id=ws_sibling.id,
        filename="sibling.txt",
        chunks=[(f"sibling note number {i}", 0.98) for i in range(20)],
    )
    target_doc = await _seed_document(
        db_session,
        workspace_id=ws_target.id,
        filename="target.txt",
        chunks=[
            ("target onboarding checklist", 0.6),
            ("target deployment runbook", 0.5),
            ("target incident review", 0.4),
        ],
    )
    for status in (DocumentStatus.PENDING, DocumentStatus.FAILED):
        await _seed_document(
            db_session,
            workspace_id=ws_target.id,
            filename=f"{status.value}.txt",
            chunks=[(f"{status.value} onboarding checklist", 0.99)],
            status=status,
        )

    await db_session.execute(text("SET LOCAL enable_seqscan = off"))
    await db_session.execute(text("SET LOCAL hnsw.ef_search = 10"))
    await db_session.commit()  # release the savepoint; SET LOCAL lasts until test rollback

    # Verify PostgreSQL's execution plan materializes the workspace filter BEFORE ranking
    # and never touches the global cross-workspace HNSW index.
    stmt = WorkspaceRetriever.build_search_statement(
        workspace_id=ws_target.id,
        query_vector=_vector_with_similarity(1.0, axis=1),
        min_similarity=0.3,
        candidate_limit=12,
    )
    compiled_sql = str(
        stmt.compile(
            dialect=db_session.bind.dialect,  # type: ignore[union-attr]
            compile_kwargs={"literal_binds": True},
        )
    )
    plan_lines = (await db_session.scalars(text(f"EXPLAIN ANALYZE {compiled_sql}"))).all()
    plan = "\n".join(plan_lines)
    assert "CTE workspace_chunks" in plan
    assert "CTE Scan on workspace_chunks" in plan
    assert "ix_document_chunks_embedding_hnsw" not in plan

    service = _service(worker_session, top_k=3, min_similarity=0.3)
    chunks = await service.search_workspace(workspace_id=ws_target.id, query="checklist")

    assert [c.content for c in chunks] == [
        "target onboarding checklist",
        "target deployment runbook",
        "target incident review",
    ]
    assert {c.workspace_id for c in chunks} == {ws_target.id}
    assert {c.document_id for c in chunks} == {target_doc.id}
    assert [c.similarity for c in chunks] == pytest.approx([0.6, 0.5, 0.4], abs=1e-4)

    # Even with a huge top_k and no threshold, only the target's own chunks come back.
    everything = await service.search_workspace(
        workspace_id=ws_target.id, query="anything", top_k=50, min_similarity=0.0
    )
    assert len(everything) == 3
    assert {c.workspace_id for c in everything} == {ws_target.id}

    answer = await service.ask_workspace(workspace_id=ws_target.id, query="checklist")
    assert {c.document_id for c in answer.citations} == {target_doc.id}
    assert answer.citations[0].score == pytest.approx(0.6, abs=1e-4)


async def test_top_k_and_min_similarity_drop_low_relevance_noise(
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
) -> None:
    owner = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=owner.id)
    await _seed_document(
        db_session,
        workspace_id=workspace.id,
        filename="handbook.txt",
        chunks=[
            ("vacation days policy", 0.91),
            ("sick leave policy", 0.72),
            ("parental leave policy", 0.55),
            ("office parking rules", 0.45),
            ("cafeteria menu", 0.2),
            ("printer drivers", 0.05),
        ],
    )

    provider = QueryAxisEmbeddingProvider()
    service = _service(worker_session, provider, top_k=10, min_similarity=0.55)

    above_threshold = await service.search_workspace(workspace_id=workspace.id, query="leave")
    assert [c.content for c in above_threshold] == [
        "vacation days policy",
        "sick leave policy",
        "parental leave policy",
    ]
    assert all(c.similarity >= 0.55 for c in above_threshold)
    assert provider.calls[-1] == (["leave"], EmbeddingTaskType.RETRIEVAL_QUERY)

    top_two = await service.search_workspace(workspace_id=workspace.id, query="leave", top_k=2)
    assert [c.content for c in top_two] == ["vacation days policy", "sick leave policy"]

    looser = await service.search_workspace(
        workspace_id=workspace.id, query="leave", min_similarity=0.4
    )
    assert [c.content for c in looser][-1] == "office parking rules"
    assert len(looser) == 4

    answer = await service.ask_workspace(workspace_id=workspace.id, query="leave")
    assert [c.snippet for c in answer.citations] == [c.content for c in above_threshold]
    assert answer.answer.startswith("Found 3 relevant passage(s).")


async def test_only_low_similarity_chunks_yield_empty_context_and_no_relevant_answer(
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
) -> None:
    owner = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=owner.id)
    await _seed_document(
        db_session,
        workspace_id=workspace.id,
        filename="noise.txt",
        chunks=[("unrelated text", 0.54), ("more noise", 0.1), ("opposite meaning", -0.4)],
    )
    service = _service(worker_session, min_similarity=0.55)

    assert await service.search_workspace(workspace_id=workspace.id, query="budget") == []

    history = [ChatMessage(role=ChatRole.USER, content="Earlier question")]
    answer = await service.ask_workspace(
        workspace_id=workspace.id, query="budget", chat_history=history
    )
    assert answer.citations == []
    assert answer.answer == NO_RELEVANT_CONTEXT_ANSWER

    # Negative cosine similarity is never surfaced, even with the threshold disabled.
    unfiltered = await service.search_workspace(
        workspace_id=workspace.id, query="budget", min_similarity=0.0
    )
    assert [c.content for c in unfiltered] == ["unrelated text", "more noise"]


async def test_empty_workspace_returns_empty_context_while_other_workspaces_have_matches(
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
) -> None:
    owner = await create_user(db_session)
    empty = await create_workspace(db_session, owner_id=owner.id, name="Empty")
    full = await create_workspace(db_session, owner_id=owner.id, name="Full")
    await _seed_document(
        db_session,
        workspace_id=full.id,
        filename="perfect.txt",
        chunks=[("perfect match", 1.0)],
    )
    service = _service(worker_session, min_similarity=0.0)

    assert await service.search_workspace(workspace_id=empty.id, query="match", top_k=50) == []
    answer = await service.ask_workspace(workspace_id=empty.id, query="match")
    assert answer.citations == []
    assert answer.answer == NO_RELEVANT_CONTEXT_ANSWER

    assert await service.search_workspace(workspace_id=uuid.uuid4(), query="match") == []


async def test_near_identical_chunks_are_deduplicated_and_slots_backfilled(
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
) -> None:
    owner = await create_user(db_session)
    workspace = await create_workspace(db_session, owner_id=owner.id)
    policy = "Employees receive twenty five paid vacation days per calendar year."

    original = await _seed_document(
        db_session,
        workspace_id=workspace.id,
        filename="policy.txt",
        chunks=[
            (policy, 0.95),
            # Overlapping window that is fully contained in the chunk above.
            ("twenty five paid vacation days per calendar year", 0.93),
            ("Unused vacation days roll over until the end of March.", 0.8),
        ],
    )
    # The same file uploaded again under another name.
    await _seed_document(
        db_session,
        workspace_id=workspace.id,
        filename="policy (copy).txt",
        chunks=[(policy.upper(), 0.94)],
    )
    await _seed_document(
        db_session,
        workspace_id=workspace.id,
        filename="leave.txt",
        chunks=[("Sick leave requires a doctor note after three days.", 0.7)],
    )
    service = _service(worker_session, top_k=3, min_similarity=0.55, dedup_threshold=0.9)

    chunks = await service.search_workspace(workspace_id=workspace.id, query="vacation")

    assert [c.content for c in chunks] == [
        policy,
        "Unused vacation days roll over until the end of March.",
        "Sick leave requires a doctor note after three days.",
    ]
    assert chunks[0].document_id == original.id
    assert len({c.chunk_id for c in chunks}) == 3


async def test_chat_api_isolates_workspaces_and_rejects_missing_gemini_token(
    client: AsyncClient,
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    alice = await create_user(db_session, email="alice@example.com", username="alice")
    bob = await create_user(db_session, email="bob@example.com", username="bob")

    ws_alice = await create_workspace(db_session, owner_id=alice.id, name="Alice")
    ws_bob = await create_workspace(db_session, owner_id=bob.id, name="Bob")

    chat_alice = await create_chat_session(
        db_session,
        workspace_id=ws_alice.id,
        user_id=alice.id,
    )
    chat_bob = await create_chat_session(
        db_session,
        workspace_id=ws_bob.id,
        user_id=bob.id,
    )

    alice_headers = {
        "Authorization": f"Bearer {(await create_auth_session(db_session, alice)).access_token}"
    }
    bob_headers = {
        "Authorization": f"Bearer {(await create_auth_session(db_session, bob)).access_token}"
    }

    service = _service(worker_session, DeterministicEmbeddingProvider(), min_similarity=0.3)
    app.dependency_overrides[get_ai_service] = lambda: service

    async def ingest(workspace_id: uuid.UUID, filename: str, body: str) -> uuid.UUID:
        path = tmp_path / filename
        path.write_text(body, encoding="utf-8")

        doc = Document(
            workspace_id=workspace_id,
            filename=filename,
            file_path=str(path),
        )
        db_session.add(doc)
        await db_session.commit()

        await service.ingest_document(
            document_id=doc.id,
            workspace_id=workspace_id,
            file_path=path,
            filename=filename,
        )
        doc.status = DocumentStatus.PROCESSED
        await db_session.commit()
        return doc.id

    alice_doc = await ingest(
        ws_alice.id,
        "roadmap.txt",
        "Quarterly roadmap for the mobile team.",
    )
    bob_doc = await ingest(
        ws_bob.id,
        "payroll.txt",
        "Payroll budget salaries executives.",
    )

    alice_chat = f"/api/v1/workspaces/{ws_alice.id}/chat"
    bob_chat = f"/api/v1/workspaces/{ws_bob.id}/chat"

    alice_payload = {"chat_id": str(chat_alice.id)}
    bob_payload = {"chat_id": str(chat_bob.id)}

    # Bob's document is a perfect match, but Alice's workspace only has irrelevant content.
    leaked = await client.post(
        alice_chat,
        headers=alice_headers,
        json={**alice_payload, "question": "payroll budget salaries executives"},
    )
    assert leaked.status_code == 200
    assert leaked.json()["citations"] == []
    assert leaked.json()["answer"] == NO_RELEVANT_CONTEXT_ANSWER

    relevant = await client.post(
        alice_chat,
        headers=alice_headers,
        json={**alice_payload, "question": "mobile team roadmap"},
    )
    assert relevant.status_code == 200

    citations = relevant.json()["citations"]
    assert citations
    assert {citation["document_id"] for citation in citations} == {str(alice_doc)}

    forbidden = await client.post(
        bob_chat,
        headers=alice_headers,
        json={**bob_payload, "question": "payroll budget"},
    )
    assert forbidden.status_code == 404

    own = await client.post(
        bob_chat,
        headers=bob_headers,
        json={**bob_payload, "question": "payroll budget"},
    )
    assert own.status_code == 200
    assert {citation["document_id"] for citation in own.json()["citations"]} == {str(bob_doc)}

    # Without the test override, calling AI endpoints without GEMINI_API_KEY returns 503.
    app.dependency_overrides.pop(get_ai_service, None)
    get_ai_service.cache_clear()
    get_embedding_service.cache_clear()

    monkeypatch.setattr(settings, "embedding_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", None)

    missing_token = await client.post(
        alice_chat,
        headers=alice_headers,
        json={**alice_payload, "question": "mobile team roadmap"},
    )
    assert missing_token.status_code == 503
    assert "GEMINI_API_KEY" in missing_token.json()["detail"]
