import asyncio
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import SecretStr

from app.api.deps import (
    close_http_client,
    get_ai_service,
    get_embedding_service,
    get_llm_provider,
)
from app.core.config import settings
from app.main import app, lifespan
from app.services.ai import (
    ChatMessage,
    ChatRole,
    GeminiEmbeddingProvider,
    GeminiLLMProvider,
    assemble_grounded_prompt,
)
from app.services.ai.schemas import RetrievedChunk


def _is_closed(http_client: httpx.AsyncClient) -> bool:
    return http_client.is_closed


def _patch_lifespan_dependencies(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    monkeypatch.setattr("app.main._recover_stale_documents", AsyncMock())

    async def idle_recovery() -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr("app.main._periodic_document_recovery", idle_recovery)
    dispose_mock = AsyncMock()
    monkeypatch.setattr("app.main.engine", SimpleNamespace(dispose=dispose_mock))
    return dispose_mock


async def test_lifespan_initializes_shares_and_closes_http_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dispose_mock = _patch_lifespan_dependencies(monkeypatch)
    monkeypatch.setattr(settings, "embedding_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", SecretStr("test-gemini-key"))

    try:
        async with lifespan(app):
            shared_client = app.state.http_client
            assert isinstance(shared_client, httpx.AsyncClient)
            assert not _is_closed(shared_client)

            embedding_service = get_embedding_service()
            llm_provider = get_llm_provider()
            assert isinstance(embedding_service.provider, GeminiEmbeddingProvider)
            assert isinstance(llm_provider, GeminiLLMProvider)
            assert embedding_service.provider._client is shared_client
            assert llm_provider._client is shared_client

            # Repeated dependency resolution reuses the same shared client.
            assert get_embedding_service() is embedding_service
            assert get_llm_provider() is llm_provider

        assert _is_closed(shared_client)
        dispose_mock.assert_awaited_once()

        # Re-entering lifespan creates a fresh open client instead of reusing the closed one.
        async with lifespan(app):
            new_client = app.state.http_client
            assert isinstance(new_client, httpx.AsyncClient)
            assert new_client is not shared_client
            assert not _is_closed(new_client)

        assert _is_closed(new_client)
    finally:
        await close_http_client()


async def test_lifespan_closes_http_client_when_exception_occurs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_lifespan_dependencies(monkeypatch)
    shared_client: httpx.AsyncClient | None = None

    async def enter_and_fail() -> None:
        nonlocal shared_client
        async with lifespan(app):
            shared_client = app.state.http_client
            assert shared_client is not None
            assert not _is_closed(shared_client)
            raise RuntimeError("boom")

    try:
        with pytest.raises(RuntimeError, match="boom"):
            await enter_and_fail()

        assert shared_client is not None
        assert _is_closed(shared_client)
    finally:
        await close_http_client()


async def test_shared_http_client_reused_across_gemini_calls_with_provider_timeouts() -> None:
    observed_timeouts: list[float | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        observed_timeouts.append(request.extensions.get("timeout", {}).get("read"))
        if request.url.path.endswith(":batchEmbedContents"):
            return httpx.Response(200, json={"embeddings": [{"values": [1.0, 0.0, 0.0, 0.0]}]})
        payload = json.dumps({"answer": "Grounded [1].", "cited_indices": [1], "grounded": True})
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": payload}]}}]},
        )

    ws_id = uuid.uuid4()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as shared_client:
        embedder = GeminiEmbeddingProvider(
            api_key="test-key",
            dimensions=4,
            timeout_seconds=12.5,
            http_client=shared_client,
        )
        llm = GeminiLLMProvider(
            api_key="test-key",
            timeout_seconds=45.0,
            max_retries=0,
            http_client=shared_client,
        )

        await embedder.embed_batch(["hello"])
        prompt = assemble_grounded_prompt(
            workspace_id=ws_id,
            query="question",
            chunks=[
                RetrievedChunk(
                    chunk_id=uuid.uuid4(),
                    workspace_id=ws_id,
                    document_id=uuid.uuid4(),
                    filename="doc.txt",
                    chunk_index=0,
                    page_number=None,
                    content="hello",
                    similarity=0.9,
                )
            ],
            chat_history=[ChatMessage(role=ChatRole.USER, content="prev")],
        )
        await llm.generate(prompt)

    assert observed_timeouts == [12.5, 45.0]
    get_ai_service.cache_clear()
