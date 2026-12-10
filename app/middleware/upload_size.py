import re
from http import HTTPStatus

from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.config import settings
from app.services.document import MAX_FILE_SIZE


def limit_upload_body(app: ASGIApp) -> ASGIApp:
    upload_path = re.compile(rf"{re.escape(settings.api_v1_prefix)}/workspaces/[^/]+/documents/?")
    max_body_size = MAX_FILE_SIZE + 64 * 1024

    async def middleware(scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or not upload_path.fullmatch(scope["path"])
        ):
            await app(scope, receive, send)
            return

        bytes_read = 0

        async def limited_receive() -> Message:
            nonlocal bytes_read
            message = await receive()

            if message["type"] == "http.request":
                bytes_read += len(message.get("body", b""))
                if bytes_read > max_body_size:
                    raise HTTPException(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)

            return message

        await app(scope, limited_receive, send)

    return middleware
