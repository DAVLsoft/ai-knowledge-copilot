import uuid
from unittest.mock import AsyncMock

import pytest
from starlette.types import Message, Receive, Scope, Send

from app.middleware.request_id import RequestIDMiddleware, request_id_var


def make_scope(
    headers: list[tuple[bytes, bytes]] | None = None,
) -> Scope:
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/test",
        "raw_path": b"/test",
        "query_string": b"",
        "headers": headers or [],
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 12345),
    }


async def make_receive() -> Message:
    return {"type": "http.request", "body": b"", "more_body": False}


@pytest.mark.asyncio
async def test_preserves_incoming_request_id() -> None:
    request_id = "client-request-123"
    scope = make_scope([(b"x-request-id", request_id.encode())])
    sent_messages: list[Message] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            }
        )

    async def send(message: Message) -> None:
        sent_messages.append(message)

    middleware = RequestIDMiddleware(app)
    await middleware(scope, make_receive, send)

    response_headers = dict(sent_messages[0]["headers"])

    assert response_headers[b"x-request-id"] == request_id.encode()


@pytest.mark.asyncio
async def test_generates_request_id_when_missing() -> None:
    scope = make_scope()
    sent_messages: list[Message] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            }
        )

    async def send(message: Message) -> None:
        sent_messages.append(message)

    middleware = RequestIDMiddleware(app)
    await middleware(scope, make_receive, send)

    response_headers = dict(sent_messages[0]["headers"])
    request_id = response_headers[b"x-request-id"].decode()

    assert uuid.UUID(request_id).version == 4


@pytest.mark.asyncio
async def test_request_id_is_available_in_context() -> None:
    request_id = "context-request-123"
    scope = make_scope([(b"x-request-id", request_id.encode())])
    captured_ids: list[str] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        captured_ids.append(request_id_var.get())
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            }
        )

    middleware = RequestIDMiddleware(app)
    await middleware(scope, make_receive, AsyncMock())

    assert captured_ids == [request_id]


@pytest.mark.asyncio
async def test_request_id_context_is_reset_after_request() -> None:
    original_request_id = request_id_var.get()
    scope = make_scope()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            }
        )

    middleware = RequestIDMiddleware(app)
    await middleware(scope, make_receive, AsyncMock())

    assert request_id_var.get() == original_request_id


@pytest.mark.asyncio
async def test_existing_response_request_id_is_replaced() -> None:
    scope = make_scope([(b"x-request-id", b"expected-id")])
    sent_messages: list[Message] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"x-request-id", b"old-id")],
            }
        )

    async def send(message: Message) -> None:
        sent_messages.append(message)

    middleware = RequestIDMiddleware(app)
    await middleware(scope, make_receive, send)

    request_id_headers = [
        value for name, value in sent_messages[0]["headers"] if name.lower() == b"x-request-id"
    ]

    assert request_id_headers == [b"expected-id"]


@pytest.mark.asyncio
async def test_non_http_scope_is_passed_through() -> None:
    scope: Scope = {"type": "lifespan"}
    receive = make_receive
    send = AsyncMock()
    app_mock = AsyncMock()

    middleware = RequestIDMiddleware(app_mock)
    await middleware(scope, receive, send)

    app_mock.assert_awaited_once_with(scope, receive, send)


@pytest.mark.asyncio
async def test_request_id_context_is_reset_when_app_raises() -> None:
    original_request_id = request_id_var.get()
    scope = make_scope([(b"x-request-id", b"error-request")])

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        raise RuntimeError("Application error")

    middleware = RequestIDMiddleware(app)

    with pytest.raises(RuntimeError, match="Application error"):
        await middleware(scope, make_receive, AsyncMock())

    assert request_id_var.get() == original_request_id
