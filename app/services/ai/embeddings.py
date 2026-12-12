"""Configurable embedding providers (Google Gemini + deterministic) with batching and retry."""

import asyncio
import hashlib
import logging
import math
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from enum import StrEnum
from http import HTTPStatus
from typing import Protocol

import httpx

from app.models.document_chunk import EMBEDDING_DIMENSIONS
from app.services.ai.exceptions import EmbeddingServiceError

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"\w+")
_RETRYABLE_STATUS_CODES = frozenset(
    {
        HTTPStatus.TOO_MANY_REQUESTS,
        HTTPStatus.INTERNAL_SERVER_ERROR,
        HTTPStatus.BAD_GATEWAY,
        HTTPStatus.SERVICE_UNAVAILABLE,
        HTTPStatus.GATEWAY_TIMEOUT,
    }
)


class EmbeddingTaskType(StrEnum):
    """Gemini task types used to optimize document vs query vector representations."""

    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


class TransientEmbeddingError(Exception):
    """Raised by providers on temporary network/rate-limit/5xx errors to trigger backoff retry."""


class EmbeddingProvider(Protocol):
    """Low-level provider that embeds a single batch of texts."""

    async def embed_batch(
        self,
        texts: Sequence[str],
        *,
        task_type: EmbeddingTaskType = EmbeddingTaskType.RETRIEVAL_DOCUMENT,
    ) -> list[list[float]]: ...


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Normalize a vector to unit L2 norm (recommended for Gemini MRL 768-d embeddings)."""
    norm = math.sqrt(sum(val * val for val in vector))
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [val / norm for val in vector]


class DeterministicEmbeddingProvider:
    """Offline feature-hashing embedder producing deterministic unit vectors of fixed dimension.

    Texts sharing vocabulary produce higher cosine similarity in pgvector without network calls.
    """

    def __init__(self, *, dimensions: int = EMBEDDING_DIMENSIONS) -> None:
        if dimensions < 1:
            raise ValueError("dimensions must be at least 1")
        self.dimensions = dimensions

    async def embed_batch(
        self,
        texts: Sequence[str],
        *,
        task_type: EmbeddingTaskType = EmbeddingTaskType.RETRIEVAL_DOCUMENT,
    ) -> list[list[float]]:
        _ = task_type
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        words = [word.casefold() for word in _WORD_RE.findall(text)]
        if not words:
            vec[0] = 1.0
            return vec

        for word in words:
            digest = hashlib.blake2b(word.encode("utf-8"), digest_size=16).digest()
            for offset in range(0, 16, 4):
                raw = int.from_bytes(digest[offset : offset + 4], "little")
                bucket = raw % self.dimensions
                sign = 1.0 if (raw & (1 << 31)) == 0 else -1.0
                vec[bucket] += sign

        normalized = l2_normalize(vec)
        if all(val == 0.0 for val in normalized):
            normalized[0] = 1.0
        return normalized


class GeminiEmbeddingProvider:
    """Google Gemini `batchEmbedContents` provider (`gemini-embedding-001`)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-embedding-001",
        dimensions: int = EMBEDDING_DIMENSIONS,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise EmbeddingServiceError("GEMINI_API_KEY is not configured")
        if dimensions < 1:
            raise ValueError("dimensions must be at least 1")

        self._api_key = api_key
        self.model = model.removeprefix("models/")
        self.dimensions = dimensions
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._client = http_client

    async def embed_batch(
        self,
        texts: Sequence[str],
        *,
        task_type: EmbeddingTaskType = EmbeddingTaskType.RETRIEVAL_DOCUMENT,
    ) -> list[list[float]]:
        if not texts:
            return []

        model_ref = f"models/{self.model}"
        url = f"{self._base_url}/{model_ref}:batchEmbedContents"
        payload = {
            "requests": [
                {
                    "model": model_ref,
                    "content": {"parts": [{"text": text}]},
                    "taskType": task_type.value,
                    "outputDimensionality": self.dimensions,
                }
                for text in texts
            ]
        }
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }

        response = await self._post(url, payload, headers)

        if response.status_code in _RETRYABLE_STATUS_CODES:
            raise TransientEmbeddingError(
                f"Gemini embeddings returned retryable HTTP {response.status_code}"
            )
        if response.status_code >= HTTPStatus.BAD_REQUEST:
            raise EmbeddingServiceError(
                f"Gemini embeddings request failed with HTTP {response.status_code}"
            )

        try:
            body = response.json()
            raw_embeddings = body["embeddings"]
            vectors = [[float(v) for v in item["values"]] for item in raw_embeddings]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingServiceError("Invalid response payload from Gemini embeddings") from exc

        return [l2_normalize(vector) for vector in vectors]

    async def _post(
        self, url: str, payload: Mapping[str, object], headers: dict[str, str]
    ) -> httpx.Response:
        try:
            if self._client is not None:
                return await self._client.post(
                    url, json=payload, headers=headers, timeout=self._timeout
                )
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                return await client.post(url, json=payload, headers=headers)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise TransientEmbeddingError("Network error calling Gemini embeddings") from exc


class BatchedEmbeddingService:
    """Splits inputs into bounded batches and retries transient provider failures with backoff."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        *,
        batch_size: int = 64,
        dimensions: int = EMBEDDING_DIMENSIONS,
        max_retries: int = 3,
        base_delay_seconds: float = 0.5,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if dimensions < 1:
            raise ValueError("dimensions must be at least 1")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if base_delay_seconds < 0:
            raise ValueError("base_delay_seconds must be non-negative")

        self.provider = provider
        self.batch_size = batch_size
        self.dimensions = dimensions
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds
        self._sleep = sleep

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document chunks in batches with retry/backoff."""
        if not texts:
            return []

        results: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors = await self._embed_batch_with_retry(
                batch, task_type=EmbeddingTaskType.RETRIEVAL_DOCUMENT
            )
            results.extend(vectors)
        return results

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single user search query with retry/backoff."""
        vectors = await self._embed_batch_with_retry(
            [query], task_type=EmbeddingTaskType.RETRIEVAL_QUERY
        )
        return vectors[0]

    async def _embed_batch_with_retry(
        self,
        batch: Sequence[str],
        *,
        task_type: EmbeddingTaskType,
    ) -> list[list[float]]:
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                vectors = await self.provider.embed_batch(batch, task_type=task_type)
                break
            except TransientEmbeddingError as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    logger.warning(
                        "Embedding batch failed after %d retries: %s", self.max_retries, exc
                    )
                    raise EmbeddingServiceError("Embedding service is unavailable") from exc
                delay = self.base_delay_seconds * (2**attempt)
                await self._sleep(delay)
            except EmbeddingServiceError:
                raise
            except Exception as exc:
                raise EmbeddingServiceError("Unexpected error during embedding generation") from exc
        else:  # pragma: no cover
            raise EmbeddingServiceError("Embedding service is unavailable") from last_error

        if len(vectors) != len(batch):
            raise EmbeddingServiceError(
                f"Embedding count mismatch: expected {len(batch)}, got {len(vectors)}"
            )
        for vector in vectors:
            if len(vector) != self.dimensions:
                raise EmbeddingServiceError(
                    f"Embedding dimension mismatch: expected {self.dimensions}, got {len(vector)}"
                )

        return vectors
