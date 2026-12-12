from uuid import uuid4

import pytest
from pydantic import BaseModel, ValidationError

from app.schemas.auth import RegisterRequest
from app.schemas.chat_session import ChatSessionCreate, ChatSessionUpdate
from app.schemas.workspace import ChatRequest


@pytest.mark.parametrize("schema", [ChatSessionCreate, ChatSessionUpdate])
def test_chat_title_length_boundary(
    schema: type[ChatSessionCreate] | type[ChatSessionUpdate],
) -> None:
    title = "x" * 255
    assert schema.model_validate({"title": title}).title == title

    with pytest.raises(ValidationError) as error:
        schema.model_validate({"title": title + "x"})

    assert error.value.errors()[0]["loc"] == ("title",)
    assert error.value.errors()[0]["type"] == "string_too_long"


@pytest.mark.parametrize(
    ("schema", "payload"),
    [
        (ChatRequest, {"chat_id": str(uuid4()), "question": "Where is the handbook?"}),
        (ChatSessionCreate, {"title": "Support"}),
        (ChatSessionUpdate, {"title": "Support"}),
        (
            RegisterRequest,
            {"email": "new@example.com", "username": "newuser", "password": "test-password"},
        ),
    ],
)
def test_request_schemas_forbid_unexpected_fields(
    schema: type[BaseModel], payload: dict[str, str]
) -> None:
    schema.model_validate(payload)

    with pytest.raises(ValidationError) as error:
        schema.model_validate({**payload, "unexpected": True})

    assert error.value.errors()[0]["loc"] == ("unexpected",)
    assert error.value.errors()[0]["type"] == "extra_forbidden"
