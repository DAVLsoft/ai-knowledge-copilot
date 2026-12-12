import logging
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import SecretStr, ValidationError
from sqlalchemy.dialects import postgresql

from app.core.config import settings
from app.core.errors import BadRequestError
from app.main import app, lifespan
from app.models.document_chunk import EMBEDDING_DIMENSIONS
from app.services.ai import (
    BatchedEmbeddingService,
    DeterministicEmbeddingProvider,
    RetrievedChunk,
    WorkspaceRetriever,
    deduplicate,
    shingles,
    text_overlap,
)
from app.services.ai.retrieval import MAX_CANDIDATES
from tests.unit.test_config import build_settings

WS = uuid.UUID("00000000-0000-0000-0000-0000000000aa")


def _chunk(content: str, similarity: float, index: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        workspace_id=WS,
        document_id=uuid.UUID(int=index),
        filename="doc.txt",
        chunk_index=index,
        content=content,
        similarity=similarity,
    )


def _retriever(session_factory: Any = None, **kwargs: Any) -> WorkspaceRetriever:
    embedder = BatchedEmbeddingService(
        DeterministicEmbeddingProvider(dimensions=EMBEDDING_DIMENSIONS)
    )
    return WorkspaceRetriever(session_factory or MagicMock(), embedder, **kwargs)


def test_shingles_are_case_insensitive_word_trigrams() -> None:
    assert shingles("Alpha beta, GAMMA delta") == {
        ("alpha", "beta", "gamma"),
        ("beta", "gamma", "delta"),
    }
    assert shingles("Short text") == {("short", "text")}
    assert shingles("?!") == frozenset()


def test_text_overlap_detects_containment_and_distinct_text() -> None:
    long_text = shingles("the quick brown fox jumps over the lazy dog")
    contained = shingles("brown fox jumps over")
    unrelated = shingles("kubernetes cluster autoscaling node pools")

    assert text_overlap(long_text, long_text) == 1.0
    assert text_overlap(long_text, contained) == 1.0
    assert text_overlap(long_text, unrelated) == 0.0
    assert text_overlap(long_text, frozenset()) == 0.0


def test_deduplicate_keeps_best_ranked_of_near_identical_chunks() -> None:
    best = _chunk("Vacation policy: employees get 25 days of paid leave per year.", 0.9, 0)
    duplicate = _chunk("vacation policy employees get 25 days of paid leave per year", 0.85, 1)
    tail_overlap = _chunk("get 25 days of paid leave", 0.8, 2)
    distinct = _chunk("Sick leave requires a doctor's note after three days.", 0.7, 3)
    other = _chunk("Remote work is allowed two days a week.", 0.6, 4)

    result = deduplicate([best, duplicate, tail_overlap, distinct, other], threshold=0.9, limit=10)
    assert result == [best, distinct, other]

    assert deduplicate([best, duplicate, distinct, other], threshold=0.9, limit=2) == [
        best,
        distinct,
    ]


def test_deduplicate_keeps_chunks_that_only_share_a_small_overlap_window() -> None:
    first = _chunk("one two three four five six seven eight nine ten", 0.9, 0)
    neighbour = _chunk("nine ten eleven twelve thirteen fourteen fifteen sixteen", 0.8, 1)

    assert deduplicate([first, neighbour], threshold=0.9, limit=5) == [first, neighbour]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"top_k": 0}, "top_k"),
        ({"min_similarity": -0.1}, "min_similarity"),
        ({"min_similarity": 1.1}, "min_similarity"),
        ({"dedup_threshold": 0.0}, "dedup_threshold"),
        ({"dedup_threshold": 1.5}, "dedup_threshold"),
        ({"candidate_multiplier": 0}, "candidate_multiplier"),
    ],
)
def test_retriever_validates_configuration(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _retriever(**kwargs)


def test_candidate_limit_over_fetches_for_dedup_but_is_capped() -> None:
    retriever = _retriever(candidate_multiplier=4)
    assert retriever._candidate_limit(5) == 20
    assert retriever._candidate_limit(100) == MAX_CANDIDATES
    assert retriever._candidate_limit(MAX_CANDIDATES + 10) == MAX_CANDIDATES + 10


def test_search_sql_filters_workspace_inside_materialized_cte_before_ranking() -> None:
    stmt = WorkspaceRetriever.build_search_statement(
        workspace_id=WS,
        query_vector=[0.0] * EMBEDDING_DIMENSIONS,
        min_similarity=0.25,
        candidate_limit=12,
    )
    compiled = stmt.compile(dialect=postgresql.dialect())  # type: ignore[no-untyped-call]
    sql = " ".join(str(compiled).split())

    cte_body = sql.split("AS MATERIALIZED", 1)[1].split(") SELECT", 1)[0]
    assert "document_chunks.workspace_id =" in cte_body
    outer = sql.split(") SELECT", 1)[1]
    assert "ORDER BY workspace_chunks.distance ASC" in outer
    assert "LIMIT" in outer
    assert compiled.params["workspace_id_1"] == WS
    assert compiled.params["distance_1"] == pytest.approx(0.75)
    assert compiled.params["param_1"] == 12


async def test_retrieve_rejects_wordless_query_and_bad_overrides_without_db() -> None:
    session_factory = MagicMock()
    retriever = _retriever(session_factory)

    with pytest.raises(BadRequestError):
        await retriever.retrieve(workspace_id=WS, query="?!")
    with pytest.raises(ValueError, match="top_k"):
        await retriever.retrieve(workspace_id=WS, query="hello", top_k=0)
    with pytest.raises(ValueError, match="min_similarity"):
        await retriever.retrieve(workspace_id=WS, query="hello", min_similarity=2.0)
    session_factory.assert_not_called()


async def test_retrieve_maps_rows_clamps_scores_and_deduplicates() -> None:
    doc_id = uuid.uuid4()

    def row(index: int, content: str, distance: float, meta: dict[str, Any] | None) -> Any:
        return {
            "id": uuid.uuid4(),
            "workspace_id": WS,
            "document_id": doc_id,
            "chunk_index": index,
            "content": content,
            "metadata_json": meta,
            "distance": distance,
        }

    rows = [
        row(0, "pgvector cosine distance search", -0.0001, {"filename": "a.md", "page_number": 3}),
        row(1, "pgvector cosine distance search", 0.1, {"filename": "a.md"}),
        row(2, "hnsw index parameters", 0.4, None),
    ]
    result = MagicMock()
    result.mappings.return_value.all.return_value = rows
    session = MagicMock()
    session.execute = AsyncMock(return_value=result)
    session_cm = MagicMock()
    session_cm.__aenter__ = AsyncMock(return_value=session)
    session_cm.__aexit__ = AsyncMock(return_value=None)

    retriever = _retriever(MagicMock(return_value=session_cm), top_k=5)
    chunks = await retriever.retrieve(workspace_id=WS, query="pgvector search")

    assert [c.chunk_index for c in chunks] == [0, 2]
    assert chunks[0].similarity == 1.0
    assert chunks[0].filename == "a.md"
    assert chunks[0].page_number == 3
    assert chunks[1].similarity == pytest.approx(0.6)
    assert chunks[1].filename == ""
    assert all(c.workspace_id == WS for c in chunks)


def test_retrieval_settings_defaults_and_validation() -> None:
    cfg = build_settings()
    assert cfg.retrieval_top_k == 5
    assert cfg.retrieval_min_similarity == 0.55
    assert cfg.retrieval_dedup_threshold == 0.9
    assert cfg.retrieval_candidate_multiplier == 4

    for field, value in [
        ("retrieval_top_k", 0),
        ("retrieval_min_similarity", 1.5),
        ("retrieval_dedup_threshold", 0.0),
        ("retrieval_candidate_multiplier", 0),
    ]:
        with pytest.raises(ValidationError):
            build_settings(**{field: value})


async def test_lifespan_warns_when_gemini_token_is_missing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        "app.main._recover_stale_documents",
        AsyncMock(),
    )
    monkeypatch.setattr(settings, "embedding_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", None)

    with caplog.at_level(logging.WARNING, logger="app.main"):
        async with lifespan(app):
            pass
    assert any("GEMINI_API_KEY is not configured" in rec.message for rec in caplog.records)

    caplog.clear()
    monkeypatch.setattr(settings, "gemini_api_key", SecretStr("token-present"))
    with caplog.at_level(logging.WARNING, logger="app.main"):
        async with lifespan(app):
            pass
    assert caplog.records == []
