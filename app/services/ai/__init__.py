"""AI/RAG service: contract, schemas, extractors, chunker, embeddings, prompting, LLM, and pgvector.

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
    AIConfigurationError,
    AIServiceError,
    DocumentParsingError,
    EmbeddingServiceError,
    LLMGenerationError,
    LLMRateLimitError,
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
from app.services.ai.llm import DeterministicLLMProvider, GeminiLLMProvider, LLMProvider
from app.services.ai.prompting import (
    NO_RELEVANT_CONTEXT_ANSWER,
    STRICT_GROUNDING_SYSTEM_INSTRUCTION,
    AssembledPrompt,
    assemble_grounded_prompt,
    bound_chat_history,
    extract_inline_indices,
    format_numbered_chunks,
    map_cited_chunks,
    resolve_grounded_answer,
    strip_invalid_inline_citations,
)
from app.services.ai.retrieval import WorkspaceRetriever, deduplicate, shingles, text_overlap
from app.services.ai.schemas import (
    ChatMessage,
    ChatRole,
    DocumentChunk,
    IngestionResult,
    LLMGenerationResult,
    RetrievedChunk,
    SourceCitation,
    TextChunk,
    WorkspaceAnswer,
)
from app.services.ai.service import PgVectorAIService
from app.services.ai.stub import StubAIService

__all__ = [
    "EXTRACTOR_REGISTRY",
    "NO_RELEVANT_CONTEXT_ANSWER",
    "STRICT_GROUNDING_SYSTEM_INSTRUCTION",
    "SUPPORTED_EXTENSIONS",
    "AIConfigurationError",
    "AIService",
    "AIServiceError",
    "AssembledPrompt",
    "BatchedEmbeddingService",
    "ChatMessage",
    "ChatRole",
    "DeterministicEmbeddingProvider",
    "DeterministicLLMProvider",
    "DocumentChunk",
    "DocumentParsingError",
    "DocxExtractor",
    "EmbeddingProvider",
    "EmbeddingServiceError",
    "EmbeddingTaskType",
    "ExtractedSegment",
    "GeminiEmbeddingProvider",
    "GeminiLLMProvider",
    "IngestionResult",
    "LLMGenerationError",
    "LLMGenerationResult",
    "LLMProvider",
    "LLMRateLimitError",
    "LLMTimeoutError",
    "PdfExtractor",
    "PgVectorAIService",
    "PlainTextExtractor",
    "RecursiveTextChunker",
    "RetrievedChunk",
    "SourceCitation",
    "StubAIService",
    "TextChunk",
    "TextExtractor",
    "TransientEmbeddingError",
    "WorkspaceAnswer",
    "WorkspaceRetriever",
    "assemble_grounded_prompt",
    "bound_chat_history",
    "count_tokens",
    "deduplicate",
    "extract_document",
    "extract_inline_indices",
    "extract_segments_from_bytes",
    "format_numbered_chunks",
    "l2_normalize",
    "map_cited_chunks",
    "normalize_text",
    "resolve_grounded_answer",
    "shingles",
    "strip_invalid_inline_citations",
    "text_overlap",
    "tokenize",
]
