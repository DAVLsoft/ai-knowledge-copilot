"""Workspace-scoped semantic retrieval over pgvector with relevance threshold and deduplication."""

import logging
import re
from collections.abc import Callable, Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import Select, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import BadRequestError
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import DocumentChunk
from app.services.ai.embeddings import BatchedEmbeddingService
from app.services.ai.schemas import RetrievedChunk

logger = logging.getLogger(__name__)

SessionFactory = Callable[[], AsyncSession]
Shingles = frozenset[tuple[str, ...]]

_WORD_RE = re.compile(r"\w+")
_SHINGLE_SIZE = 3
# Hard cap on rows pulled from PostgreSQL per query, whatever top_k * multiplier asks for.
MAX_CANDIDATES = 200


def has_searchable_words(text: str) -> bool:
    return _WORD_RE.search(text) is not None


def shingles(text: str, size: int = _SHINGLE_SIZE) -> Shingles:
    """Case-insensitive word n-grams; texts shorter than `size` words become a single n-gram."""
    words = [word.casefold() for word in _WORD_RE.findall(text)]
    if not words:
        return frozenset()
    if len(words) < size:
        return frozenset({tuple(words)})
    return frozenset(tuple(words[idx : idx + size]) for idx in range(len(words) - size + 1))


def text_overlap(first: Shingles, second: Shingles) -> float:
    """Overlap coefficient |A ∩ B| / min(|A|, |B|).

    Unlike Jaccard it reaches 1.0 when one chunk is fully contained in another, which is what
    happens with overlapping windows (a short tail chunk inside its neighbour) and re-uploads.
    """
    if not first or not second:
        return 0.0
    return len(first & second) / min(len(first), len(second))


def deduplicate(
    chunks: Sequence[RetrievedChunk], *, threshold: float, limit: int
) -> list[RetrievedChunk]:
    """Keep the best-ranked chunk of every near-identical group, preserving the input order."""
    kept: list[tuple[RetrievedChunk, Shingles]] = []
    for chunk in chunks:
        if len(kept) >= limit:
            break
        chunk_shingles = shingles(chunk.content)
        if any(text_overlap(chunk_shingles, other) >= threshold for _, other in kept):
            continue
        kept.append((chunk, chunk_shingles))
    return [chunk for chunk, _ in kept]


class WorkspaceRetriever:
    """Embeds the query and returns the top-k most similar chunks of ONE workspace.

    Isolation: rows are restricted to `workspace_id` inside a `MATERIALIZED` CTE, so PostgreSQL
    filters the tenant's chunks *before* computing distances, ranking and applying `LIMIT`.
    An approximate HNSW scan over the whole table would filter *after* picking global
    neighbours, which may silently return fewer (or zero) rows for small workspaces. Here the
    search is exact within the workspace and other tenants' chunks are never even ranked.

    Noise control: chunks below `min_similarity` are dropped in SQL, and near-identical chunks
    (overlapping windows, duplicate uploads) are collapsed so they don't waste LLM context.
    """

    def __init__(
        self,
        session_factory: SessionFactory,
        embedder: BatchedEmbeddingService,
        *,
        top_k: int = 5,
        min_similarity: float = 0.55,
        dedup_threshold: float = 0.9,
        candidate_multiplier: int = 4,
    ) -> None:
        _validate_top_k(top_k)
        _validate_min_similarity(min_similarity)
        if not 0.0 < dedup_threshold <= 1.0:
            raise ValueError("dedup_threshold must be in (0, 1]")
        if candidate_multiplier < 1:
            raise ValueError("candidate_multiplier must be at least 1")

        self._session_factory = session_factory
        self._embedder = embedder
        self.top_k = top_k
        self.min_similarity = min_similarity
        self.dedup_threshold = dedup_threshold
        self.candidate_multiplier = candidate_multiplier

    async def retrieve(
        self,
        *,
        workspace_id: UUID,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> list[RetrievedChunk]:
        """Return up to `top_k` distinct chunks of `workspace_id`, most similar first.

        An empty list means the workspace has no chunk relevant enough for the query.
        """
        limit = self.top_k if top_k is None else top_k
        threshold = self.min_similarity if min_similarity is None else min_similarity
        _validate_top_k(limit)
        _validate_min_similarity(threshold)
        if not has_searchable_words(query):
            raise BadRequestError("Query must contain at least one word")

        query_vector = await self._embedder.embed_query(query)
        stmt = self.build_search_statement(
            workspace_id=workspace_id,
            query_vector=query_vector,
            min_similarity=threshold,
            candidate_limit=self._candidate_limit(limit),
        )
        async with self._session_factory() as session:
            rows = (await session.execute(stmt)).mappings().all()

        candidates = [_to_retrieved_chunk(row) for row in rows]
        results = deduplicate(candidates, threshold=self.dedup_threshold, limit=limit)
        logger.debug(
            "Retrieved %d/%d chunk(s) for workspace %s (min_similarity=%.3f, top_k=%d)",
            len(results),
            len(candidates),
            workspace_id,
            threshold,
            limit,
        )
        return results

    @staticmethod
    def build_search_statement(
        *,
        workspace_id: UUID,
        query_vector: Sequence[float],
        min_similarity: float,
        candidate_limit: int,
    ) -> Select[Any]:
        distance = DocumentChunk.embedding.cosine_distance(query_vector)
        scoped = (
            select(
                DocumentChunk.id,
                DocumentChunk.workspace_id,
                DocumentChunk.document_id,
                DocumentChunk.chunk_index,
                DocumentChunk.content,
                DocumentChunk.metadata_json,
                distance.label("distance"),
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                DocumentChunk.workspace_id == workspace_id,
                Document.workspace_id == workspace_id,
                Document.status == DocumentStatus.PROCESSED,
            )
            .cte("workspace_chunks")
            .prefix_with("MATERIALIZED")
        )
        return (
            select(scoped)
            .where(scoped.c.distance <= 1.0 - min_similarity)
            .order_by(
                scoped.c.distance.asc(),
                scoped.c.document_id.asc(),
                scoped.c.chunk_index.asc(),
            )
            .limit(candidate_limit)
        )

    def _candidate_limit(self, limit: int) -> int:
        return max(limit, min(limit * self.candidate_multiplier, MAX_CANDIDATES))


def _to_retrieved_chunk(row: Any) -> RetrievedChunk:
    meta: dict[str, Any] = row["metadata_json"] or {}
    similarity = 1.0 - float(row["distance"])
    return RetrievedChunk(
        chunk_id=row["id"],
        workspace_id=row["workspace_id"],
        document_id=row["document_id"],
        filename=str(meta.get("filename", "")),
        chunk_index=row["chunk_index"],
        page_number=meta.get("page_number"),
        content=row["content"],
        similarity=max(0.0, min(1.0, similarity)),
    )


def _validate_top_k(top_k: int) -> None:
    if top_k < 1:
        raise ValueError("top_k must be positive")


def _validate_min_similarity(min_similarity: float) -> None:
    if not 0.0 <= min_similarity <= 1.0:
        raise ValueError("min_similarity must be in [0, 1]")
