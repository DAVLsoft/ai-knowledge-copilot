"""AI/RAG service: contract, schemas, extractors, chunker, embeddings, pgvector service, and stub.

Routes should import from here and depend on `AIServiceDep` (app.api.deps).
"""

from app.services.ai.chunker import RecursiveTextChunker, count_tokens, tokenize
from app.services.ai.embeddings import (
    BatchedEmbeddingService,
    DeterministicEmbeddingProvider,
    EmbeddingProvider,
    EmbeddingTaskType,
    GeminiEmbeddingProvider,
    TransientEmbeddingError,
    l2_normalize,
)
from app.services.ai.exceptions import (
    AIServiceError,
    DocumentParsingError,
    EmbeddingServiceError,
    LLMGenerationError,
    LLMTimeoutError,
)
from app.services.ai.extractors import (
    EXTRACTOR_REGISTRY,
    SUPPORTED_EXTENSIONS,
    DocxExtractor,
    ExtractedSegment,
    PdfExtractor,
    PlainTextExtractor,
    TextExtractor,
    extract_document,
    extract_segments_from_bytes,
    normalize_text,
)
from app.services.ai.interface import AIService
from app.services.ai.schemas import (
    ChatMessage,
    ChatRole,
    DocumentChunk,
    IngestionResult,
    SourceCitation,
    TextChunk,
    WorkspaceAnswer,
)
from app.services.ai.service import PgVectorAIService
from app.services.ai.stub import StubAIService

__all__ = [
    "EXTRACTOR_REGISTRY",
    "SUPPORTED_EXTENSIONS",
    "AIService",
    "AIServiceError",
    "BatchedEmbeddingService",
    "ChatMessage",
    "ChatRole",
    "DeterministicEmbeddingProvider",
    "DocumentChunk",
    "DocumentParsingError",
    "DocxExtractor",
    "EmbeddingProvider",
    "EmbeddingServiceError",
    "EmbeddingTaskType",
    "ExtractedSegment",
    "GeminiEmbeddingProvider",
    "IngestionResult",
    "LLMGenerationError",
    "LLMTimeoutError",
    "PdfExtractor",
    "PgVectorAIService",
    "PlainTextExtractor",
    "RecursiveTextChunker",
    "SourceCitation",
    "StubAIService",
    "TextChunk",
    "TextExtractor",
    "TransientEmbeddingError",
    "WorkspaceAnswer",
    "count_tokens",
    "extract_document",
    "extract_segments_from_bytes",
    "l2_normalize",
    "normalize_text",
    "tokenize",
]
