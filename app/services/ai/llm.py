import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable, Mapping
from http import HTTPStatus
from typing import Any, Protocol

import httpx

from app.services.ai.exceptions import (
    LLMGenerationError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.services.ai.prompting import AssembledPrompt
from app.services.ai.schemas import ChatRole, LLMGenerationResult

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_RETRYABLE_SERVER_STATUSES = frozenset(
    {
        HTTPStatus.INTERNAL_SERVER_ERROR,
        HTTPStatus.BAD_GATEWAY,
        HTTPStatus.SERVICE_UNAVAILABLE,
        HTTPStatus.GATEWAY_TIMEOUT,
    }
)
_RESPONSE_SCHEMA: dict[str, object] = {
    "type": "OBJECT",
    "properties": {
        "answer": {"type": "STRING"},
        "cited_indices": {
            "type": "ARRAY",
            "items": {"type": "INTEGER"},
        },
        "grounded": {"type": "BOOLEAN"},
    },
    "required": ["answer", "cited_indices", "grounded"],
}


class LLMProvider(Protocol):
    async def generate(self, prompt: AssembledPrompt) -> LLMGenerationResult: ...


class DeterministicLLMProvider:
    def __init__(self, *, snippet_length: int = 200) -> None:
        if snippet_length < 1:
            raise ValueError("snippet_length must be positive")
        self.snippet_length = snippet_length

    async def generate(self, prompt: AssembledPrompt) -> LLMGenerationResult:
        top = prompt.chunks[0]
        indices = list(range(1, len(prompt.chunks) + 1))
        answer = (
            f"Found {len(prompt.chunks)} relevant passage(s). "
            f"Most relevant, from {top.filename} [1]: {top.content[: self.snippet_length]}"
        )
        return LLMGenerationResult(answer=answer, cited_indices=indices, grounded=True)


class GeminiLLMProvider:
    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        temperature: float = 0.1,
        max_output_tokens: int = 1024,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        base_delay_seconds: float = 0.5,
        http_client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if not api_key.strip():
            raise LLMGenerationError("GEMINI_API_KEY is not configured")
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0")
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if base_delay_seconds < 0:
            raise ValueError("base_delay_seconds must be non-negative")

        self._api_key = api_key
        self.model = model.removeprefix("models/")
        self._base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self._timeout = timeout_seconds
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds
        self._client = http_client
        self._sleep = sleep

    async def generate(self, prompt: AssembledPrompt) -> LLMGenerationResult:
        url = f"{self._base_url}/models/{self.model}:generateContent"
        payload = self._build_payload(prompt)
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        response = await self._post_with_retry(url, payload, headers)
        return _parse_gemini_response(response)

    def _build_payload(self, prompt: AssembledPrompt) -> dict[str, object]:
        contents: list[dict[str, object]] = [
            {
                "role": "user" if msg.role == ChatRole.USER else "model",
                "parts": [{"text": msg.content}],
            }
            for msg in prompt.history
        ]
        contents.append({"role": "user", "parts": [{"text": prompt.user_message}]})
        return {
            "systemInstruction": {"parts": [{"text": prompt.system_instruction}]},
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
                "responseMimeType": "application/json",
                "responseSchema": _RESPONSE_SCHEMA,
            },
        }

    async def _post_with_retry(
        self,
        url: str,
        payload: Mapping[str, object],
        headers: dict[str, str],
    ) -> httpx.Response:
        for attempt in range(self.max_retries + 1):
            try:
                response = await self._post_once(url, payload, headers)
            except httpx.TimeoutException as exc:
                if attempt >= self.max_retries:
                    logger.warning("Gemini LLM timed out after %d retries", self.max_retries)
                    raise LLMTimeoutError("The AI model did not respond in time") from exc
                await self._backoff(attempt)
                continue
            except httpx.TransportError as exc:
                if attempt >= self.max_retries:
                    logger.warning("Gemini LLM network failure after %d retries", self.max_retries)
                    raise LLMGenerationError("Network error calling Gemini LLM") from exc
                await self._backoff(attempt)
                continue

            status = response.status_code
            if status == HTTPStatus.TOO_MANY_REQUESTS:
                if attempt >= self.max_retries:
                    raise LLMRateLimitError
                await self._backoff(attempt)
                continue

            if status in _RETRYABLE_SERVER_STATUSES:
                if attempt >= self.max_retries:
                    if status == HTTPStatus.GATEWAY_TIMEOUT:
                        raise LLMTimeoutError("Gemini LLM timed out upstream (HTTP 504)")
                    raise LLMGenerationError(f"Gemini LLM failed with HTTP {status}")
                await self._backoff(attempt)
                continue

            if status >= HTTPStatus.BAD_REQUEST:
                raise LLMGenerationError(f"Gemini LLM request failed with HTTP {status}")

            return response

        raise LLMGenerationError("Failed to generate an answer")  # pragma: no cover

    async def _post_once(
        self,
        url: str,
        payload: Mapping[str, object],
        headers: dict[str, str],
    ) -> httpx.Response:
        if self._client is not None:
            return await self._client.post(
                url, json=payload, headers=headers, timeout=self._timeout
            )
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            return await client.post(url, json=payload, headers=headers)

    async def _backoff(self, attempt: int) -> None:
        await self._sleep(self.base_delay_seconds * (2**attempt))


def _parse_gemini_response(response: httpx.Response) -> LLMGenerationResult:
    try:
        body: dict[str, Any] = response.json()
    except ValueError as exc:
        raise LLMGenerationError("Invalid JSON response from Gemini LLM") from exc

    candidates = body.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise LLMGenerationError("Gemini LLM returned no candidates")

    first = candidates[0]
    if not isinstance(first, dict):
        raise LLMGenerationError("Malformed candidate in Gemini LLM response")

    content = first.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list) or not parts:
        raise LLMGenerationError("Gemini LLM candidate contains no text parts")

    raw_text = "".join(
        part["text"]
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    ).strip()
    if not raw_text:
        raise LLMGenerationError("Gemini LLM returned an empty text payload")

    cleaned = _CODE_FENCE_RE.sub("", raw_text).strip()
    try:
        parsed = json.loads(cleaned)
    except ValueError as exc:
        raise LLMGenerationError("Gemini LLM did not return valid structured JSON") from exc

    if not isinstance(parsed, dict) or not isinstance(parsed.get("answer"), str):
        raise LLMGenerationError("Gemini LLM JSON payload is missing `answer`")

    raw_indices = parsed.get("cited_indices", [])
    if not isinstance(raw_indices, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in raw_indices
    ):
        raise LLMGenerationError("Gemini LLM JSON payload has invalid `cited_indices`")

    grounded = parsed.get("grounded", True)
    if not isinstance(grounded, bool):
        raise LLMGenerationError("Gemini LLM JSON payload has invalid `grounded` flag")

    return LLMGenerationResult(
        answer=parsed["answer"],
        cited_indices=raw_indices,
        grounded=grounded,
    )
