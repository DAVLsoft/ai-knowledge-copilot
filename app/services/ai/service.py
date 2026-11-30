"""PostgreSQL + pgvector implementation of `AIService`."""

import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import BadRequestError
from app.models.document_chunk import DocumentChunk
from app.services.ai.chunker import RecursiveTextChunker
from app.services.ai.embeddings import BatchedEmbeddingService
from app.services.ai.exceptions import DocumentParsingError
from app.services.ai.extractors import extract_document
from app.services.ai.schemas import (
    ChatMessage,
    IngestionResult,
    SourceCitation,
    WorkspaceAnswer,
)

_WORD_RE = re.compile(r"\w+")

SessionFactory = Callable[[], AsyncSession]


class PgVectorAIService:
    """Persists chunk embeddings in PostgreSQL (`pgvector`) and queries them by cosine distance.

    Opens its own short-lived session per operation, so it is safe to call from background
    tasks that outlive the request-scoped session.
    """

    def __init__(
        self,
        session_factory: SessionFactory,
        embedder: BatchedEmbeddingService,
        *,
        chunker: RecursiveTextChunker | None = None,
        top_k: int = 5,
        snippet_length: int = 200,
    ) -> None:
        if min(top_k, snippet_length) < 1:
            raise ValueError("top_k and snippet_length must be positive")
        self._session_factory = session_factory
        self._embedder = embedder
        self._chunker = chunker or RecursiveTextChunker()
        self.top_k = top_k
        self.snippet_length = snippet_length

    async def ingest_document(
        self,
        *,
        document_id: UUID,
        workspace_id: UUID,
        file_path: str | Path,
        filename: str,
    ) -> IngestionResult:
        segments = await extract_document(file_path, filename)
        raw_chunks = self._chunker.chunk_segments(
            segments,
            workspace_id=workspace_id,
            document_id=document_id,
            filename=filename,
        )
        searchable_chunks = [chunk for chunk in raw_chunks if _WORD_RE.search(chunk.text)]
        if not searchable_chunks:
            raise DocumentParsingError("Document contains no searchable words")

        # Generate all embeddings BEFORE touching existing DB rows so failed retries
        # never wipe previously stored chunks of a document.
        vectors = await self._embedder.embed_documents([chunk.text for chunk in searchable_chunks])

        async with self._session_factory() as session, session.begin():
            await session.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
            orm_chunks = [
                DocumentChunk(
                    workspace_id=workspace_id,
                    document_id=document_id,
                    chunk_index=idx,
                    content=chunk.text,
                    metadata_json={
                        "filename": chunk.filename,
                        "page_number": chunk.page_number,
                        "token_count": chunk.token_count,
                    },
                    embedding=vector,
                )
                for idx, (chunk, vector) in enumerate(zip(searchable_chunks, vectors, strict=True))
            ]
            session.add_all(orm_chunks)

        return IngestionResult(
            document_id=document_id,
            workspace_id=workspace_id,
            chunk_count=len(searchable_chunks),
        )

    async def ask_workspace(
        self,
        *,
        workspace_id: UUID,
        query: str,
        chat_history: Sequence[ChatMessage] = (),
    ) -> WorkspaceAnswer:
        if not _WORD_RE.search(query):
            raise BadRequestError("Query must contain at least one word")

        query_vector = await self._embedder.embed_query(query)
        distance_col = DocumentChunk.embedding.cosine_distance(query_vector)

        stmt = (
            select(DocumentChunk, distance_col.label("distance"))
            .where(DocumentChunk.workspace_id == workspace_id)
            .order_by(distance_col.asc(), DocumentChunk.chunk_index.asc())
            .limit(self.top_k)
        )
        citations: list[SourceCitation] = []
        async with self._session_factory() as session:
            rows = (await session.execute(stmt)).all()
            for row in rows:
                chunk: DocumentChunk = row[0]
                distance = float(row[1])
                similarity = max(0.0, min(1.0, round(1.0 - distance, 4)))
                meta: dict[str, Any] = chunk.metadata_json or {}
                citations.append(
                    SourceCitation(
                        document_id=chunk.document_id,
                        filename=str(meta.get("filename", "")),
                        chunk_index=chunk.chunk_index,
                        page_number=meta.get("page_number"),
                        snippet=chunk.content[: self.snippet_length],
                        score=similarity,
                    )
                )

        return WorkspaceAnswer(
            answer=self._format_answer(citations, chat_history), citations=citations
        )

    @staticmethod
    def _format_answer(citations: list[SourceCitation], chat_history: Sequence[ChatMessage]) -> str:
        context = f" Considered {len(chat_history)} previous message(s)." if chat_history else ""
        if not citations:
            return "No relevant information found in this workspace's documents." + context
        top = citations[0]
        return (
            f"Found {len(citations)} relevant passage(s). "
            f"Most relevant, from {top.filename}: {top.snippet}" + context
        )
