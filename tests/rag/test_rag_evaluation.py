from io import BytesIO
from uuid import UUID

from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.deps import get_ai_service
from app.core.config import settings
from app.main import app
from app.models.chat_message import WorkspaceChatMessage
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import EMBEDDING_DIMENSIONS
from app.models.workspace import Workspace
from app.services.ai import (
    STRICT_GROUNDING_SYSTEM_INSTRUCTION,
    AssembledPrompt,
    BatchedEmbeddingService,
    DeterministicEmbeddingProvider,
    LLMGenerationResult,
    PgVectorAIService,
    RecursiveTextChunker,
)
from app.services.auth import create_auth_session
from tests.integration.factories import create_user, create_workspace
from tests.rag.dataset import EvaluationDataset, GoldenCase, load_evaluation_dataset

DETERMINISTIC_RAG_MIN_SIMILARITY = 0.20


class GroundedSynthesizingLLM:
    """Deterministic LLM double synthesizing answers strictly from numbered prompt passages."""

    def __init__(
        self, *, ungrounded: bool = False, extra_fabricated_indices: tuple[int, ...] = ()
    ) -> None:
        self.ungrounded = ungrounded
        self.extra_fabricated_indices = extra_fabricated_indices
        self.prompts: list[AssembledPrompt] = []

    async def generate(self, prompt: AssembledPrompt) -> LLMGenerationResult:
        self.prompts.append(prompt)
        if self.ungrounded:
            return LLMGenerationResult(
                answer="This question is not covered in the workspace documents [1].",
                cited_indices=[1],
                grounded=False,
            )

        passages = [f"{chunk.content} [{idx}]" for idx, chunk in enumerate(prompt.chunks, start=1)]
        if self.extra_fabricated_indices:
            fake_refs = " ".join(f"[{idx}]" for idx in self.extra_fabricated_indices)
            passages.append(f"Unsupported {fake_refs}.")
        indices = [*range(1, len(prompt.chunks) + 1), *self.extra_fabricated_indices]
        return LLMGenerationResult(
            answer=" ".join(passages),
            cited_indices=indices,
            grounded=True,
        )


def _build_rag_service(
    worker_session: async_sessionmaker[AsyncSession],
    llm: GroundedSynthesizingLLM,
    *,
    top_k: int = settings.retrieval_top_k,
    min_similarity: float = DETERMINISTIC_RAG_MIN_SIMILARITY,
) -> PgVectorAIService:
    embedder = BatchedEmbeddingService(
        DeterministicEmbeddingProvider(dimensions=EMBEDDING_DIMENSIONS),
        dimensions=EMBEDDING_DIMENSIONS,
    )
    return PgVectorAIService(
        session_factory=worker_session,
        embedder=embedder,
        llm=llm,
        chunker=RecursiveTextChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        ),
        top_k=top_k,
        min_similarity=min_similarity,
        dedup_threshold=settings.retrieval_dedup_threshold,
        candidate_multiplier=settings.retrieval_candidate_multiplier,
    )


async def _seed_curated_workspaces(
    db_session: AsyncSession,
    service: PgVectorAIService,
    dataset: EvaluationDataset,
) -> tuple[dict[str, Workspace], dict[str, UUID]]:
    owner = await create_user(db_session, email="rag-eval@example.com", username="rageval")
    workspaces: dict[str, Workspace] = {}
    doc_ids_by_name: dict[str, UUID] = {}

    for workspace_key, docs in dataset.workspaces.items():
        ws = await create_workspace(db_session, owner_id=owner.id, name=workspace_key)
        workspaces[workspace_key] = ws
        for sample in docs:
            doc = Document(
                workspace_id=ws.id,
                filename=sample.filename,
                file_path=str(sample.path),
                status=DocumentStatus.PROCESSED,
            )
            db_session.add(doc)
            await db_session.commit()
            await service.ingest_document(
                document_id=doc.id,
                workspace_id=ws.id,
                file_path=sample.path,
                filename=sample.filename,
            )
            doc_ids_by_name[sample.filename] = doc.id

    return workspaces, doc_ids_by_name


def test_curated_dataset_covers_all_required_categories() -> None:
    dataset = load_evaluation_dataset()
    categories = {case.category for case in dataset.cases}
    assert categories == {
        "single_doc_lookup",
        "multi_doc_synthesis",
        "out_of_scope",
        "cross_workspace_isolation",
    }
    for docs in dataset.workspaces.values():
        assert docs
        for doc in docs:
            assert doc.path.is_file(), f"Missing sample document: {doc.path}"
            assert doc.path.read_text(encoding="utf-8").strip()

    for case in dataset.cases:
        assert case.workspace in dataset.workspaces


async def test_rag_golden_cases_deterministic_retrieval_and_grounding(
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
) -> None:
    dataset = load_evaluation_dataset()
    llm = GroundedSynthesizingLLM()
    service = _build_rag_service(worker_session, llm)
    workspaces, doc_ids_by_name = await _seed_curated_workspaces(db_session, service, dataset)

    for case in dataset.cases:
        llm.ungrounded = case.force_ungrounded_llm
        prompts_before = len(llm.prompts)
        workspace = workspaces[case.workspace]

        answer = await service.ask_workspace(workspace_id=workspace.id, query=case.query)
        cited_filenames = {citation.filename for citation in answer.citations}

        for expected_doc in case.expected_documents:
            assert expected_doc in cited_filenames, (
                f"{case.case_id}: expected {expected_doc} in {cited_filenames}"
            )
            for citation in answer.citations:
                if citation.filename == expected_doc:
                    assert citation.document_id == doc_ids_by_name[expected_doc]
                    assert 0.0 <= citation.score <= 1.0
                    assert citation.snippet

        for forbidden_doc in case.forbidden_documents:
            assert forbidden_doc not in cited_filenames, (
                f"{case.case_id}: forbidden document {forbidden_doc} leaked into citations"
            )

        assert len(answer.citations) >= case.min_citations, f"{case.case_id}: too few citations"
        if not case.expect_grounded:
            assert answer.citations == [], f"{case.case_id}: expected empty citations"

        for expected_text in case.expected_answer_substrings:
            assert expected_text in answer.answer, (
                f"{case.case_id}: missing {expected_text!r} in {answer.answer!r}"
            )

        if len(llm.prompts) > prompts_before:
            prompt = llm.prompts[-1]
            assert prompt.system_instruction == STRICT_GROUNDING_SYSTEM_INSTRUCTION
            assert prompt.workspace_id == workspace.id
            assert {chunk.workspace_id for chunk in prompt.chunks} == {workspace.id}
            for forbidden_doc in case.forbidden_documents:
                assert forbidden_doc not in prompt.context_block


async def test_rag_dedup_and_fabricated_citation_filtering_in_pgvector(
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
) -> None:
    dataset = load_evaluation_dataset()
    llm = GroundedSynthesizingLLM(extra_fabricated_indices=(0, 99))
    service = _build_rag_service(worker_session, llm, top_k=2)
    workspaces, _ = await _seed_curated_workspaces(db_session, service, dataset)
    acme = workspaces["acme_engineering"]

    case = next(c for c in dataset.cases if c.case_id == "multi_leave_and_incident_with_dedup")
    answer = await service.ask_workspace(workspace_id=acme.id, query=case.query)

    cited_files = {c.filename for c in answer.citations}
    assert cited_files == {"hr_leave_policy.md", "incident_runbook.txt"}
    assert "leave_policy_summary.txt" not in cited_files
    assert "[99]" not in answer.answer
    assert "[0]" not in answer.answer
    assert "[1]" in answer.answer
    assert "[2]" in answer.answer


async def test_rag_end_to_end_chat_api_with_sample_documents(
    client: AsyncClient,
    db_session: AsyncSession,
    worker_session: async_sessionmaker[AsyncSession],
) -> None:
    dataset = load_evaluation_dataset()
    llm = GroundedSynthesizingLLM()
    service = _build_rag_service(worker_session, llm)
    app.dependency_overrides[get_ai_service] = lambda: service

    alice = await create_user(db_session, email="alice-rag@example.com", username="alicerag")
    bob = await create_user(db_session, email="bob-rag@example.com", username="bobrag")
    alice_headers = {
        "Authorization": f"Bearer {(await create_auth_session(db_session, alice)).access_token}"
    }
    bob_headers = {
        "Authorization": f"Bearer {(await create_auth_session(db_session, bob)).access_token}"
    }

    alice_ws = await create_workspace(db_session, owner_id=alice.id, name="Acme")
    bob_ws = await create_workspace(db_session, owner_id=bob.id, name="Finance")

    for sample in dataset.workspaces["acme_engineering"]:
        resp = await client.post(
            f"/api/v1/workspaces/{alice_ws.id}/documents",
            headers=alice_headers,
            files={"file": (sample.filename, BytesIO(sample.path.read_bytes()), "text/plain")},
        )
        assert resp.status_code == 201

    for sample in dataset.workspaces["finance_confidential"]:
        resp = await client.post(
            f"/api/v1/workspaces/{bob_ws.id}/documents",
            headers=bob_headers,
            files={"file": (sample.filename, BytesIO(sample.path.read_bytes()), "text/plain")},
        )
        assert resp.status_code == 201

    alice_chat = (
        await client.post(f"/api/v1/workspaces/{alice_ws.id}/chats", headers=alice_headers, json={})
    ).json()["id"]
    bob_chat = (
        await client.post(f"/api/v1/workspaces/{bob_ws.id}/chats", headers=bob_headers, json={})
    ).json()["id"]

    def _by_id(case_id: str) -> GoldenCase:
        return next(c for c in dataset.cases if c.case_id == case_id)

    multi = _by_id("multi_onboarding_and_incident")
    multi_resp = await client.post(
        f"/api/v1/workspaces/{alice_ws.id}/chat",
        headers=alice_headers,
        json={"chat_id": alice_chat, "question": multi.query},
    )
    assert multi_resp.status_code == 200
    multi_body = multi_resp.json()
    assert set(multi.expected_documents).issubset({c["filename"] for c in multi_body["citations"]})

    isolated = _by_id("isolation_acme_cannot_access_orion_compensation")
    iso_resp = await client.post(
        f"/api/v1/workspaces/{alice_ws.id}/chat",
        headers=alice_headers,
        json={"chat_id": alice_chat, "question": isolated.query},
    )
    assert iso_resp.status_code == 200
    assert iso_resp.json()["citations"] == []

    denied = await client.post(
        f"/api/v1/workspaces/{bob_ws.id}/chat",
        headers=alice_headers,
        json={"chat_id": bob_chat, "question": isolated.query},
    )
    assert denied.status_code == 404

    saved = (
        await db_session.scalars(
            select(WorkspaceChatMessage)
            .where(WorkspaceChatMessage.chat_id == UUID(alice_chat))
            .order_by(WorkspaceChatMessage.id)
        )
    ).all()
    assert [len(msg.sources) for msg in saved] == [0, len(multi_body["citations"]), 0, 0]
