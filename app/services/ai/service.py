"""PostgreSQL + pgvector + grounded LLM implementation of `AIService`."""

import logging
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

from sqlalchemy import delete, select

from app.models.document import Document, DocumentStatus
from app.models.document_chunk import DocumentChunk
from app.services.ai.chunker import RecursiveTextChunker
from app.services.ai.embeddings import BatchedEmbeddingService
from app.services.ai.exceptions import DocumentParsingError
from app.services.ai.extractors import extract_document
from app.services.ai.llm import DeterministicLLMProvider, LLMProvider
from app.services.ai.prompting import (
    NO_RELEVANT_CONTEXT_ANSWER,
    assemble_grounded_prompt,
    resolve_grounded_answer,
)
from app.services.ai.retrieval import SessionFactory, WorkspaceRetriever, has_searchable_words
from app.services.ai.schemas import (
    ChatMessage,
    IngestionResult,
    RetrievedChunk,
    WorkspaceAnswer,
)
from app.services.document_errors import DocumentLeaseLostError

logger = logging.getLogger(__name__)


class PgVectorAIService:
    """Persists chunk embeddings in `pgvector` and grounds LLM answers in workspace context"""

    def __init__(
        self,
        session_factory: SessionFactory,
        embedder: BatchedEmbeddingService,
        *,
        llm: LLMProvider | None = None,
        chunker: RecursiveTextChunker | None = None,
        top_k: int = 5,
        min_similarity: float = 0.55,
        dedup_threshold: float = 0.9,
        candidate_multiplier: int = 4,
        snippet_length: int = 200,
        max_history_messages: int = 10,
        max_history_chars: int = 6000,
    ) -> None:
        if snippet_length < 1:
            raise ValueError("snippet_length must be positive")
        if max_history_messages < 0:
            raise ValueError("max_history_messages must be non-negative")
        if max_history_chars < 0:
            raise ValueError("max_history_chars must be non-negative")

        self._session_factory = session_factory
        self._embedder = embedder
        self._llm: LLMProvider = llm or DeterministicLLMProvider(snippet_length=snippet_length)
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
        self.max_history_messages = max_history_messages
        self.max_history_chars = max_history_chars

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
        processing_token: UUID | None = None,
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
            document_query = select(Document.id).where(Document.id == document_id)
            if processing_token is not None:
                document_query = document_query.where(
                    Document.status == DocumentStatus.PENDING,
                    Document.processing_token == processing_token,
                )

            result = await session.execute(document_query.with_for_update())
            if result.scalar_one_or_none() is None:
                if processing_token is not None:
                    raise DocumentLeaseLostError("Document processing lease has been lost")
                logger.info(
                    "Skipping chunk persistence because document %s no longer exists",
                    document_id,
                )
                return IngestionResult(
                    document_id=document_id,
                    workspace_id=workspace_id,
                    chunk_count=0,
                )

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
        context_chunks = await self.retriever.retrieve(workspace_id=workspace_id, query=query)
        if not context_chunks:
            return WorkspaceAnswer(answer=NO_RELEVANT_CONTEXT_ANSWER, citations=[])

        prompt = assemble_grounded_prompt(
            workspace_id=workspace_id,
            query=query,
            chunks=context_chunks,
            chat_history=chat_history,
            max_history_messages=self.max_history_messages,
            max_history_chars=self.max_history_chars,
        )
        generation = await self._llm.generate(prompt)
        return resolve_grounded_answer(
            result=generation,
            chunks=context_chunks,
            snippet_length=self.snippet_length,
        )

    async def search_workspace(
        self,
        *,
        workspace_id: UUID,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> list[RetrievedChunk]:
        """Raw semantic search returning workspace-isolated context chunks."""
        return await self.retriever.retrieve(
            workspace_id=workspace_id,
            query=query,
            top_k=top_k,
            min_similarity=min_similarity,
        )


__all__ = ["NO_RELEVANT_CONTEXT_ANSWER", "PgVectorAIService"]
