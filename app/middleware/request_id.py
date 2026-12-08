import logging
import uuid
from contextvars import ContextVar

from starlette.types import ASGIApp, Message, Receive, Scope, Send

REQUEST_ID_HEADER = b"x-request-id"

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
request_method_var: ContextVar[str] = ContextVar("request_method", default="-")
request_path_var: ContextVar[str] = ContextVar("request_path", default="-")
request_status_code_var: ContextVar[int | None] = ContextVar(
    "request_status_code",
    default=None,
)


logger = logging.getLogger(__name__)


class RequestIDMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        incoming_request_id = headers.get(REQUEST_ID_HEADER)

        request_id = (
            incoming_request_id.decode("latin-1") if incoming_request_id else str(uuid.uuid4())
        )

        scope.setdefault("state", {})["request_id"] = request_id

        request_id_token = request_id_var.set(request_id)
        method_token = request_method_var.set(scope["method"])
        path_token = request_path_var.set(scope["path"])
        status_token = request_status_code_var.set(None)

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                request_status_code_var.set(message["status"])
                logger.info("HTTP request completed")

                response_headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() != REQUEST_ID_HEADER
                ]
                response_headers.append((REQUEST_ID_HEADER, request_id.encode("latin-1")))
                message = {**message, "headers": response_headers}

            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            request_id_var.reset(request_id_token)
            request_method_var.reset(method_token)
            request_path_var.reset(path_token)
            request_status_code_var.reset(status_token)
