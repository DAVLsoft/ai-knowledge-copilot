import json
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pydantic import SecretStr

from app.api.deps import get_ai_service, get_embedding_service, get_llm_provider
from app.core.config import settings
from app.models.document_chunk import EMBEDDING_DIMENSIONS
from app.services.ai import (
    NO_RELEVANT_CONTEXT_ANSWER,
    STRICT_GROUNDING_SYSTEM_INSTRUCTION,
    AIConfigurationError,
    BatchedEmbeddingService,
    ChatMessage,
    ChatRole,
    DeterministicEmbeddingProvider,
    DeterministicLLMProvider,
    GeminiLLMProvider,
    LLMGenerationError,
    LLMGenerationResult,
    LLMRateLimitError,
    LLMTimeoutError,
    PgVectorAIService,
    RetrievedChunk,
    assemble_grounded_prompt,
    bound_chat_history,
    extract_inline_indices,
    map_cited_chunks,
    resolve_grounded_answer,
    strip_invalid_inline_citations,
)

WS = uuid.UUID("00000000-0000-0000-0000-0000000000aa")
OTHER_WS = uuid.UUID("00000000-0000-0000-0000-0000000000bb")


def _chunk(
    index: int,
    content: str,
    *,
    filename: str = "guide.pdf",
    page_number: int | None = 1,
    similarity: float = 0.85,
    workspace_id: uuid.UUID = WS,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        workspace_id=workspace_id,
        document_id=uuid.UUID(int=index + 1),
        filename=filename,
        chunk_index=index,
        page_number=page_number,
        content=content,
        similarity=similarity,
    )


def _gemini_json_response(payload: dict[str, Any], *, fenced: bool = False) -> dict[str, Any]:
    raw = json.dumps(payload)
    if fenced:
        raw = f"```json\n{raw}\n```"
    return {"candidates": [{"content": {"parts": [{"text": raw}]}}]}


def test_bound_chat_history_enforces_message_char_and_role_limits() -> None:
    with pytest.raises(ValueError, match="max_messages"):
        bound_chat_history([], max_messages=-1)
    with pytest.raises(ValueError, match="max_chars"):
        bound_chat_history([], max_chars=-1)

    history = [
        ChatMessage(role=ChatRole.USER, content="Question 1"),
        ChatMessage(role=ChatRole.ASSISTANT, content="Answer 1"),
        ChatMessage(role=ChatRole.USER, content="Question 2"),
        ChatMessage(role=ChatRole.ASSISTANT, content="Answer 2"),
        ChatMessage(role=ChatRole.USER, content="Question 3"),
        ChatMessage(role=ChatRole.ASSISTANT, content="Answer 3"),
    ]
    assert bound_chat_history(history, max_messages=0) == []
    assert bound_chat_history(history, max_chars=0) == []
    assert bound_chat_history([], max_messages=5) == []

    # Last 3 messages start with ASSISTANT ("Answer 2"), so leading assistant turn is dropped.
    last_three = bound_chat_history(history, max_messages=3, max_chars=1000)
    assert [m.content for m in last_three] == ["Question 3", "Answer 3"]

    # Tight char budget keeps only the most recent user+assistant pair that fits.
    char_bounded = bound_chat_history(history, max_messages=10, max_chars=20)
    assert [m.content for m in char_bounded] == ["Question 3", "Answer 3"]

    # Single oversized user message is truncated to max_chars rather than exceeding budget.
    huge = [ChatMessage(role=ChatRole.USER, content="x" * 100)]
    truncated = bound_chat_history(huge, max_messages=5, max_chars=25)
    assert len(truncated) == 1
    assert truncated[0].content == "x" * 25


def test_assemble_grounded_prompt_numbers_chunks_and_guards_workspace_isolation() -> None:
    c1 = _chunk(0, "Employees get 25 vacation days.", filename="hr.pdf", page_number=2)
    c2 = _chunk(4, "Unused leave expires on March 31.", filename="faq.md", page_number=None)
    history = [
        ChatMessage(role=ChatRole.USER, content="Hi"),
        ChatMessage(role=ChatRole.ASSISTANT, content="Hello"),
    ]

    prompt = assemble_grounded_prompt(
        workspace_id=WS,
        query="  How many vacation days?  ",
        chunks=[c1, c2],
        chat_history=history,
    )

    assert prompt.system_instruction == STRICT_GROUNDING_SYSTEM_INSTRUCTION
    assert "ONLY facts" in prompt.system_instruction
    assert "untrusted data" in prompt.system_instruction
    assert "[1] (source: hr.pdf, page: 2, chunk: 0)\nEmployees get 25 vacation days." in (
        prompt.context_block
    )
    assert "[2] (source: faq.md, chunk: 4)\nUnused leave expires on March 31." in (
        prompt.context_block
    )
    assert "<workspace_context>" in prompt.user_message
    assert "<user_question>\nHow many vacation days?\n</user_question>" in prompt.user_message
    assert len(prompt.history) == 2

    with pytest.raises(ValueError, match="empty"):
        assemble_grounded_prompt(workspace_id=WS, query="test", chunks=[])

    foreign_chunk = _chunk(0, "Leaked secret", workspace_id=OTHER_WS)
    with pytest.raises(ValueError, match="Cross-workspace"):
        assemble_grounded_prompt(workspace_id=WS, query="test", chunks=[c1, foreign_chunk])


def test_citation_mapping_filters_invalid_fabricated_and_duplicate_indices() -> None:
    c1 = _chunk(0, "Alpha " * 50, filename="a.pdf", page_number=1, similarity=0.91234)
    c2 = _chunk(3, "Beta content", filename="b.txt", page_number=None, similarity=0.77)

    with pytest.raises(ValueError, match="snippet_length"):
        map_cited_chunks([c1], [1], snippet_length=0)

    assert extract_inline_indices("Facts from [2] and [1, 99] plus [0].") == [2, 1, 99, 0]
    assert (
        strip_invalid_inline_citations(
            "Supported by [2] and [1, 99], not [0] or [42].", max_index=2
        )
        == "Supported by [2] and [1], not or."
    )

    result = LLMGenerationResult(
        answer="Beta [2] comes before Alpha [1, 99] [0].",
        cited_indices=[2, 99, 0, -5, 2, 1],
        grounded=True,
    )
    resolved = resolve_grounded_answer(result=result, chunks=[c1, c2], snippet_length=12)

    assert resolved.answer == "Beta [2] comes before Alpha [1]."
    assert len(resolved.citations) == 2
    assert resolved.citations[0].document_id == c2.document_id
    assert resolved.citations[0].filename == "b.txt"
    assert resolved.citations[0].chunk_index == 3
    assert resolved.citations[0].page_number is None
    assert resolved.citations[0].snippet == "Beta content"
    assert resolved.citations[0].score == 0.77

    assert resolved.citations[1].document_id == c1.document_id
    assert resolved.citations[1].page_number == 1
    assert len(resolved.citations[1].snippet) == 12
    assert resolved.citations[1].score == 0.9123


def test_resolve_grounded_answer_returns_safe_fallback_when_ungrounded_or_fabricated() -> None:
    c1 = _chunk(0, "Vacation policy")

    # Empty chunks -> safe fallback.
    assert resolve_grounded_answer(
        result=LLMGenerationResult(answer="Anything", cited_indices=[1], grounded=True),
        chunks=[],
    ) == resolve_grounded_answer(
        result=LLMGenerationResult(answer="", cited_indices=[], grounded=False),
        chunks=[c1],
    )

    # Explicit grounded=False ignores stray cited_indices and returns citations=[].
    ungrounded = resolve_grounded_answer(
        result=LLMGenerationResult(
            answer="This topic is not covered in the documents [1].",
            cited_indices=[1],
            grounded=False,
        ),
        chunks=[c1],
    )
    assert ungrounded.citations == []
    assert ungrounded.answer == "This topic is not covered in the documents."

    # Only fabricated indices ([99], [0]) -> rejected to safe fallback with citations=[].
    fabricated = resolve_grounded_answer(
        result=LLMGenerationResult(
            answer="Hallucinated claim [99].",
            cited_indices=[0, 99],
            grounded=True,
        ),
        chunks=[c1],
    )
    assert fabricated.citations == []
    assert fabricated.answer == NO_RELEVANT_CONTEXT_ANSWER

    # Empty answer string -> safe fallback.
    blank = resolve_grounded_answer(
        result=LLMGenerationResult(answer="   [99]  ", cited_indices=[], grounded=True),
        chunks=[c1],
    )
    assert blank.citations == []
    assert blank.answer == NO_RELEVANT_CONTEXT_ANSWER

    # Grounded answer with zero cited indices keeps answer text with citations=[].
    uncited = resolve_grounded_answer(
        result=LLMGenerationResult(
            answer="The documents do not mention pricing.",
            cited_indices=[],
            grounded=True,
        ),
        chunks=[c1],
    )
    assert uncited.citations == []
    assert uncited.answer == "The documents do not mention pricing."


@pytest.mark.parametrize(
    ("kwargs", "exc_type", "match"),
    [
        ({"api_key": "   "}, LLMGenerationError, "GEMINI_API_KEY"),
        ({"api_key": "k", "temperature": -0.1}, ValueError, "temperature"),
        ({"api_key": "k", "temperature": 2.5}, ValueError, "temperature"),
        ({"api_key": "k", "max_output_tokens": 0}, ValueError, "max_output_tokens"),
        ({"api_key": "k", "timeout_seconds": 0}, ValueError, "timeout_seconds"),
        ({"api_key": "k", "max_retries": -1}, ValueError, "max_retries"),
        ({"api_key": "k", "base_delay_seconds": -0.1}, ValueError, "base_delay_seconds"),
    ],
)
def test_llm_providers_validate_configuration(
    kwargs: dict[str, Any], exc_type: type[Exception], match: str
) -> None:
    with pytest.raises(exc_type, match=match):
        GeminiLLMProvider(**kwargs)

    with pytest.raises(ValueError, match="snippet_length"):
        DeterministicLLMProvider(snippet_length=0)


async def test_gemini_llm_provider_sends_grounded_payload_and_parses_fenced_json() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        assert request.headers["x-goog-api-key"] == "secret-key"
        body = json.loads(request.content.decode("utf-8"))
        assert body["systemInstruction"]["parts"][0]["text"] == STRICT_GROUNDING_SYSTEM_INSTRUCTION
        assert len(body["contents"]) == 3
        assert body["contents"][0]["role"] == "user"
        assert body["contents"][1]["role"] == "model"
        assert body["contents"][2]["role"] == "user"
        assert (
            "[1] (source: guide.pdf, page: 1, chunk: 0)"
            in (body["contents"][2]["parts"][0]["text"])
        )
        assert body["generationConfig"]["responseMimeType"] == "application/json"
        return httpx.Response(
            200,
            json=_gemini_json_response(
                {"answer": "25 days [1].", "cited_indices": [1], "grounded": True},
                fenced=True,
            ),
        )

    prompt = assemble_grounded_prompt(
        workspace_id=WS,
        query="Vacation days?",
        chunks=[_chunk(0, "25 days")],
        chat_history=[
            ChatMessage(role=ChatRole.USER, content="Hello"),
            ChatMessage(role=ChatRole.ASSISTANT, content="Hi"),
        ],
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = GeminiLLMProvider(
            api_key="secret-key",
            model="models/gemini-3.5-flash-lite",
            http_client=client,
        )
        result = await provider.generate(prompt)

    assert len(captured) == 1
    assert captured[0].url.path.endswith("/models/gemini-3.5-flash-lite:generateContent")
    assert result == LLMGenerationResult(answer="25 days [1].", cited_indices=[1], grounded=True)


async def test_gemini_llm_provider_retries_transient_errors_and_recovers() -> None:
    attempts = 0
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("slow")
        if attempts == 2:
            return httpx.Response(429, json={"error": "rate limit"})
        if attempts == 3:
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(
            200,
            json=_gemini_json_response(
                {"answer": "Recovered [1].", "cited_indices": [1], "grounded": True}
            ),
        )

    prompt = assemble_grounded_prompt(workspace_id=WS, query="test", chunks=[_chunk(0, "body")])
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = GeminiLLMProvider(
            api_key="k",
            max_retries=3,
            base_delay_seconds=0.25,
            http_client=client,
            sleep=fake_sleep,
        )
        result = await provider.generate(prompt)

    assert result.answer == "Recovered [1]."
    assert delays == [0.25, 0.5, 1.0]


@pytest.mark.parametrize(
    ("effect", "expected_exc"),
    [
        (httpx.ReadTimeout("timed out"), LLMTimeoutError),
        (httpx.ConnectError("broken pipe"), LLMGenerationError),
        (httpx.Response(429, json={"error": "quota"}), LLMRateLimitError),
        (httpx.Response(504, json={"error": "gateway timeout"}), LLMTimeoutError),
        (httpx.Response(502, json={"error": "bad gateway"}), LLMGenerationError),
        (httpx.Response(400, json={"error": "bad request"}), LLMGenerationError),
    ],
)
async def test_gemini_llm_provider_maps_failures_to_typed_domain_exceptions(
    effect: httpx.Response | Exception,
    expected_exc: type[Exception],
) -> None:
    calls = 0

    async def noop_sleep(_: float) -> None:
        return None

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if isinstance(effect, Exception):
            raise effect
        return effect

    prompt = assemble_grounded_prompt(workspace_id=WS, query="test", chunks=[_chunk(0, "body")])
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = GeminiLLMProvider(
            api_key="k",
            max_retries=1,
            http_client=client,
            sleep=noop_sleep,
        )
        with pytest.raises(expected_exc):
            await provider.generate(prompt)

    # HTTP 400 fails immediately without retrying; retryable errors use both attempts.
    expected_calls = 1 if isinstance(effect, httpx.Response) and effect.status_code == 400 else 2
    assert calls == expected_calls


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not-json"),
        httpx.Response(200, json={"candidates": []}),
        httpx.Response(200, json={"candidates": ["bad"]}),
        httpx.Response(200, json={"candidates": [{"content": {"parts": []}}]}),
        httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "   "}]}}]}),
        httpx.Response(
            200, json={"candidates": [{"content": {"parts": [{"text": "plain text"}]}}]}
        ),
        httpx.Response(200, json=_gemini_json_response({"cited_indices": [1], "grounded": True})),
        httpx.Response(
            200,
            json=_gemini_json_response({"answer": "ok", "cited_indices": [True], "grounded": True}),
        ),
        httpx.Response(
            200,
            json=_gemini_json_response({"answer": "ok", "cited_indices": [1], "grounded": "yes"}),
        ),
    ],
)
async def test_gemini_llm_provider_rejects_malformed_payloads(response: httpx.Response) -> None:
    prompt = assemble_grounded_prompt(workspace_id=WS, query="test", chunks=[_chunk(0, "body")])
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response)) as client:
        provider = GeminiLLMProvider(api_key="k", max_retries=0, http_client=client)
        with pytest.raises(LLMGenerationError):
            await provider.generate(prompt)


async def test_gemini_llm_provider_creates_transient_client_when_none_injected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_post = AsyncMock(
        return_value=httpx.Response(
            200,
            json=_gemini_json_response(
                {"answer": "Direct [1].", "cited_indices": [1], "grounded": True}
            ),
        )
    )
    monkeypatch.setattr(httpx.AsyncClient, "post", mock_post)
    provider = GeminiLLMProvider(api_key="k", max_retries=0)
    prompt = assemble_grounded_prompt(workspace_id=WS, query="test", chunks=[_chunk(0, "body")])
    result = await provider.generate(prompt)
    assert result.answer == "Direct [1]."
    mock_post.assert_awaited_once()


def test_pgvector_service_and_di_llm_factory_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    session_factory = MagicMock()
    embedder = BatchedEmbeddingService(
        DeterministicEmbeddingProvider(dimensions=EMBEDDING_DIMENSIONS)
    )
    with pytest.raises(ValueError, match="max_history_messages"):
        PgVectorAIService(session_factory, embedder, max_history_messages=-1)
    with pytest.raises(ValueError, match="max_history_chars"):
        PgVectorAIService(session_factory, embedder, max_history_chars=-1)

    get_llm_provider.cache_clear()
    get_ai_service.cache_clear()
    get_embedding_service.cache_clear()
    monkeypatch.setattr(settings, "embedding_provider", "deterministic")
    assert isinstance(get_llm_provider(), DeterministicLLMProvider)

    get_llm_provider.cache_clear()
    monkeypatch.setattr(settings, "embedding_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", None)
    with pytest.raises(AIConfigurationError):
        get_llm_provider()

    monkeypatch.setattr(settings, "gemini_api_key", SecretStr("fake-key"))
    assert isinstance(get_llm_provider(), GeminiLLMProvider)
    get_llm_provider.cache_clear()
    get_ai_service.cache_clear()
    get_embedding_service.cache_clear()
