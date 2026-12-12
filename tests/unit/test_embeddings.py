import json
import math
import uuid
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pydantic import SecretStr

from app.api.deps import get_ai_service, get_embedding_service
from app.core.config import settings
from app.core.errors import BadRequestError
from app.models.document_chunk import EMBEDDING_DIMENSIONS
from app.services.ai import (
    AIConfigurationError,
    BatchedEmbeddingService,
    DeterministicEmbeddingProvider,
    DocumentParsingError,
    EmbeddingServiceError,
    EmbeddingTaskType,
    GeminiEmbeddingProvider,
    PgVectorAIService,
    RecursiveTextChunker,
    TransientEmbeddingError,
    l2_normalize,
)
from app.services.document_errors import DocumentLeaseLostError


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_l2_normalize_handles_zero_and_nonzero_vectors() -> None:
    assert l2_normalize([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]
    unit = l2_normalize([3.0, 4.0])
    assert math.isclose(unit[0], 0.6)
    assert math.isclose(unit[1], 0.8)


async def test_deterministic_provider_produces_consistent_unit_vectors() -> None:
    provider = DeterministicEmbeddingProvider(dimensions=64)
    vectors = await provider.embed_batch(
        [
            "PostgreSQL pgvector cosine similarity",
            "pgvector cosine index in PostgreSQL",
            "unrelated culinary recipe for pancakes",
            "???",
        ]
    )

    assert len(vectors) == 4
    for vec in vectors:
        assert len(vec) == 64
        assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, rel_tol=1e-6)

    # Texts sharing words have higher cosine similarity than unrelated texts.
    assert _dot(vectors[0], vectors[1]) > _dot(vectors[0], vectors[2])
    assert await provider.embed_batch(["PostgreSQL pgvector cosine similarity"]) == [vectors[0]]


def test_deterministic_and_gemini_providers_validate_inputs() -> None:
    with pytest.raises(ValueError, match="dimensions"):
        DeterministicEmbeddingProvider(dimensions=0)
    with pytest.raises(EmbeddingServiceError, match="GEMINI_API_KEY"):
        GeminiEmbeddingProvider(api_key="   ")
    with pytest.raises(ValueError, match="dimensions"):
        GeminiEmbeddingProvider(api_key="test-key", dimensions=0)


async def test_gemini_provider_formats_batch_request_and_normalizes_vectors() -> None:
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        payload = json.loads(request.content.decode("utf-8"))
        assert len(payload["requests"]) == 2
        for entry in payload["requests"]:
            assert entry["model"] == "models/gemini-embedding-001"
            assert entry["taskType"] == "RETRIEVAL_DOCUMENT"
            assert entry["outputDimensionality"] == 4
        return httpx.Response(
            200,
            json={
                "embeddings": [
                    {"values": [3.0, 4.0, 0.0, 0.0]},
                    {"values": [0.0, 0.0, 5.0, 0.0]},
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = GeminiEmbeddingProvider(
            api_key="gemini-test-key",
            model="models/gemini-embedding-001",
            dimensions=4,
            http_client=client,
        )
        assert await provider.embed_batch([]) == []
        vectors = await provider.embed_batch(["first chunk", "second chunk"])

    assert len(captured_requests) == 1
    assert captured_requests[0].headers["x-goog-api-key"] == "gemini-test-key"
    assert str(captured_requests[0].url).endswith(
        "/v1beta/models/gemini-embedding-001:batchEmbedContents"
    )
    assert math.isclose(vectors[0][0], 0.6)
    assert math.isclose(vectors[0][1], 0.8)
    assert math.isclose(vectors[1][2], 1.0)


@pytest.mark.parametrize("status_code", [429, 500, 502, 503, 504])
async def test_gemini_provider_raises_transient_error_on_retryable_status(
    status_code: int,
) -> None:
    transport = httpx.MockTransport(lambda _req: httpx.Response(status_code, json={}))
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiEmbeddingProvider(api_key="key", dimensions=4, http_client=client)
        with pytest.raises(TransientEmbeddingError):
            await provider.embed_batch(["hello"])


async def test_gemini_provider_handles_network_client_and_payload_errors() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as client:
        provider = GeminiEmbeddingProvider(api_key="key", dimensions=4, http_client=client)
        with pytest.raises(TransientEmbeddingError, match="Network error"):
            await provider.embed_batch(["hello"])

    bad_status = httpx.MockTransport(lambda _req: httpx.Response(403, json={"error": "denied"}))
    async with httpx.AsyncClient(transport=bad_status) as client:
        provider = GeminiEmbeddingProvider(api_key="key", dimensions=4, http_client=client)
        with pytest.raises(EmbeddingServiceError, match="HTTP 403"):
            await provider.embed_batch(["hello"])

    bad_json = httpx.MockTransport(lambda _req: httpx.Response(200, json={"unexpected": []}))
    async with httpx.AsyncClient(transport=bad_json) as client:
        provider = GeminiEmbeddingProvider(api_key="key", dimensions=4, http_client=client)
        with pytest.raises(EmbeddingServiceError, match="Invalid response"):
            await provider.embed_batch(["hello"])


async def test_batched_service_splits_batches_and_retries_with_exponential_backoff() -> None:
    calls: list[tuple[list[str], EmbeddingTaskType]] = []
    delays: list[float] = []
    attempts_for_second_batch = 0

    class FlakyProvider:
        async def embed_batch(
            self,
            texts: Sequence[str],
            *,
            task_type: EmbeddingTaskType = EmbeddingTaskType.RETRIEVAL_DOCUMENT,
        ) -> list[list[float]]:
            nonlocal attempts_for_second_batch
            if texts[0] == "c3" and attempts_for_second_batch < 2:
                attempts_for_second_batch += 1
                raise TransientEmbeddingError("rate limited")
            calls.append((list(texts), task_type))
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    async def record_sleep(seconds: float) -> None:
        delays.append(seconds)

    service = BatchedEmbeddingService(
        FlakyProvider(),
        batch_size=2,
        dimensions=4,
        max_retries=3,
        base_delay_seconds=0.25,
        sleep=record_sleep,
    )

    assert await service.embed_documents([]) == []
    doc_vectors = await service.embed_documents(["c1", "c2", "c3", "c4", "c5"])
    query_vec = await service.embed_query("search query")

    assert len(doc_vectors) == 5
    assert query_vec == [1.0, 0.0, 0.0, 0.0]
    assert delays == [0.25, 0.5]
    assert calls == [
        (["c1", "c2"], EmbeddingTaskType.RETRIEVAL_DOCUMENT),
        (["c3", "c4"], EmbeddingTaskType.RETRIEVAL_DOCUMENT),
        (["c5"], EmbeddingTaskType.RETRIEVAL_DOCUMENT),
        (["search query"], EmbeddingTaskType.RETRIEVAL_QUERY),
    ]


async def test_batched_service_raises_embedding_service_error_on_exhausted_or_bad_output() -> None:
    async def noop_sleep(_: float) -> None:
        return None

    always_transient = MagicMock()
    always_transient.embed_batch = AsyncMock(side_effect=TransientEmbeddingError("503"))
    service = BatchedEmbeddingService(
        always_transient, batch_size=2, dimensions=4, max_retries=2, sleep=noop_sleep
    )
    with pytest.raises(EmbeddingServiceError, match="unavailable"):
        await service.embed_documents(["a"])
    assert always_transient.embed_batch.await_count == 3

    wrong_count = MagicMock()
    wrong_count.embed_batch = AsyncMock(return_value=[[1.0, 0.0, 0.0, 0.0]])
    service_count = BatchedEmbeddingService(wrong_count, dimensions=4)
    with pytest.raises(EmbeddingServiceError, match="count mismatch"):
        await service_count.embed_documents(["a", "b"])

    wrong_dim = MagicMock()
    wrong_dim.embed_batch = AsyncMock(return_value=[[1.0, 0.0]])
    service_dim = BatchedEmbeddingService(wrong_dim, dimensions=4)
    with pytest.raises(EmbeddingServiceError, match="dimension mismatch"):
        await service_dim.embed_documents(["a"])

    unexpected = MagicMock()
    unexpected.embed_batch = AsyncMock(side_effect=RuntimeError("boom"))
    service_unexpected = BatchedEmbeddingService(unexpected, dimensions=4)
    with pytest.raises(EmbeddingServiceError, match="Unexpected error"):
        await service_unexpected.embed_documents(["a"])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"batch_size": 0}, "batch_size"),
        ({"dimensions": 0}, "dimensions"),
        ({"max_retries": -1}, "max_retries"),
        ({"base_delay_seconds": -0.1}, "base_delay_seconds"),
    ],
)
def test_batched_service_validates_configuration(kwargs: dict[str, object], match: str) -> None:
    provider = DeterministicEmbeddingProvider(dimensions=4)
    with pytest.raises(ValueError, match=match):
        BatchedEmbeddingService(provider, **kwargs)  # type: ignore[arg-type]


async def test_pgvector_service_validation_and_di_factory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    session_factory = MagicMock()
    embedder = BatchedEmbeddingService(
        DeterministicEmbeddingProvider(dimensions=EMBEDDING_DIMENSIONS)
    )

    with pytest.raises(ValueError, match="positive"):
        PgVectorAIService(session_factory=session_factory, embedder=embedder, top_k=0)
    with pytest.raises(ValueError, match="snippet_length"):
        PgVectorAIService(session_factory=session_factory, embedder=embedder, snippet_length=0)

    service = PgVectorAIService(
        session_factory=session_factory,
        embedder=embedder,
        chunker=RecursiveTextChunker(chunk_size=32, chunk_overlap=4),
        top_k=4,
        min_similarity=0.35,
    )
    assert service.top_k == 4
    assert service.min_similarity == 0.35
    with pytest.raises(BadRequestError):
        await service.ask_workspace(workspace_id=uuid.uuid4(), query="!!!")

    punct_file = tmp_path / "punct.txt"
    punct_file.write_text("--- === ***", encoding="utf-8")
    with pytest.raises(DocumentParsingError, match="no searchable words"):
        await service.ingest_document(
            document_id=uuid.uuid4(),
            workspace_id=uuid.uuid4(),
            file_path=punct_file,
            filename="punct.txt",
        )

    get_embedding_service.cache_clear()
    monkeypatch.setattr(settings, "embedding_provider", "deterministic")
    det_service = get_embedding_service()
    assert isinstance(det_service.provider, DeterministicEmbeddingProvider)
    get_ai_service.cache_clear()
    assert isinstance(get_ai_service(), PgVectorAIService)
    get_ai_service.cache_clear()

    get_embedding_service.cache_clear()
    monkeypatch.setattr(settings, "embedding_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", None)
    with pytest.raises(AIConfigurationError, match="GEMINI_API_KEY"):
        get_embedding_service()

    monkeypatch.setattr(settings, "gemini_api_key", SecretStr("fake-gemini-key"))
    gem_service = get_embedding_service()
    assert isinstance(gem_service.provider, GeminiEmbeddingProvider)
    get_embedding_service.cache_clear()


@pytest.mark.parametrize("with_token", [False, True])
async def test_pgvector_ingest_checks_document_existence_after_embedding(
    tmp_path: Path,
    with_token: bool,
) -> None:
    file_path = tmp_path / "deleted.txt"
    file_path.write_text("Some searchable document content.", encoding="utf-8")

    missing_result = MagicMock()
    missing_result.scalar_one_or_none.return_value = None

    session = MagicMock()
    session.execute = AsyncMock(return_value=missing_result)
    session.add_all = MagicMock()

    session_ctx = MagicMock()
    session_ctx.__aenter__ = AsyncMock(return_value=session)
    session_ctx.__aexit__ = AsyncMock(return_value=None)
    session_ctx.begin = MagicMock(return_value=session_ctx)

    # Support `async with self._session_factory() as session, session.begin():`
    begin_ctx = MagicMock()
    begin_ctx.__aenter__ = AsyncMock(return_value=None)
    begin_ctx.__aexit__ = AsyncMock(return_value=None)
    session.begin = MagicMock(return_value=begin_ctx)

    session_factory = MagicMock(return_value=session_ctx)
    embedder = BatchedEmbeddingService(
        DeterministicEmbeddingProvider(dimensions=EMBEDDING_DIMENSIONS)
    )
    service = PgVectorAIService(session_factory=session_factory, embedder=embedder)

    doc_id = uuid.uuid4()
    ws_id = uuid.uuid4()
    token = uuid.uuid4() if with_token else None

    if with_token:
        with pytest.raises(DocumentLeaseLostError, match="lease has been lost"):
            await service.ingest_document(
                document_id=doc_id,
                workspace_id=ws_id,
                file_path=file_path,
                filename="deleted.txt",
                processing_token=token,
            )
    else:
        result = await service.ingest_document(
            document_id=doc_id,
            workspace_id=ws_id,
            file_path=file_path,
            filename="deleted.txt",
            processing_token=None,
        )
        assert result.document_id == doc_id
        assert result.workspace_id == ws_id
        assert result.chunk_count == 0

    # Only the existence check SELECT ... FOR UPDATE ran; no chunk DELETE or add_all.
    session.execute.assert_awaited_once()
    assert "FROM documents" in str(session.execute.await_args.args[0])
    session.add_all.assert_not_called()
