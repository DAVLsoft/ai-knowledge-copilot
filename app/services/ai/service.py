"""PostgreSQL + pgvector implementation of `AIService`."""

from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

from sqlalchemy import delete

from app.models.document_chunk import DocumentChunk
from app.services.ai.chunker import RecursiveTextChunker
from app.services.ai.embeddings import BatchedEmbeddingService
from app.services.ai.exceptions import DocumentParsingError
from app.services.ai.extractors import extract_document
from app.services.ai.retrieval import SessionFactory, WorkspaceRetriever, has_searchable_words
from app.services.ai.schemas import (
    ChatMessage,
    IngestionResult,
    RetrievedChunk,
    SourceCitation,
    WorkspaceAnswer,
)

NO_RELEVANT_CONTEXT_ANSWER = "No relevant information found in this workspace's documents."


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
        min_similarity: float = 0.55,
        dedup_threshold: float = 0.9,
        candidate_multiplier: int = 4,
        snippet_length: int = 200,
    ) -> None:
        if snippet_length < 1:
            raise ValueError("snippet_length must be positive")
        self._session_factory = session_factory
        self._embedder = embedder
        self._chunker = chunker or RecursiveTextChunker()
        self.retriever = WorkspaceRetriever(
            session_factory,
            embedder,
            top_k=top_k,
            min_similarity=min_similarity,
            dedup_threshold=dedup_threshold,
            candidate_multiplier=candidate_multiplier,
        )
        self.snippet_length = snippet_length

    @property
    def top_k(self) -> int:
        return self.retriever.top_k

    @property
    def min_similarity(self) -> float:
        return self.retriever.min_similarity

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
        searchable_chunks = [chunk for chunk in raw_chunks if has_searchable_words(chunk.text)]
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
        # Only chunks of this workspace that pass the similarity threshold (deduplicated)
        # are used; an empty context yields a "nothing found" answer instead of noise.
        context_chunks = await self.retriever.retrieve(workspace_id=workspace_id, query=query)
        citations = [self._to_citation(chunk) for chunk in context_chunks]
        return WorkspaceAnswer(
            answer=self._format_answer(citations, chat_history), citations=citations
        )

    async def search_workspace(
        self,
        *,
        workspace_id: UUID,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> list[RetrievedChunk]:
        """Raw semantic search returning numbered-ready context chunks for LLM prompting."""
        return await self.retriever.retrieve(
            workspace_id=workspace_id,
            query=query,
            top_k=top_k,
            min_similarity=min_similarity,
        )

    def _to_citation(self, chunk: RetrievedChunk) -> SourceCitation:
        return SourceCitation(
            document_id=chunk.document_id,
            filename=chunk.filename,
            chunk_index=chunk.chunk_index,
            page_number=chunk.page_number,
            snippet=chunk.content[: self.snippet_length],
            score=round(chunk.similarity, 4),
        )

    @staticmethod
    def _format_answer(citations: list[SourceCitation], chat_history: Sequence[ChatMessage]) -> str:
        context = f" Considered {len(chat_history)} previous message(s)." if chat_history else ""
        if not citations:
            return NO_RELEVANT_CONTEXT_ANSWER + context
        top = citations[0]
        return (
            f"Found {len(citations)} relevant passage(s). "
            f"Most relevant, from {top.filename}: {top.snippet}" + context
        )
