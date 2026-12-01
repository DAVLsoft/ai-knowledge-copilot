from http import HTTPStatus
from typing import Annotated

from fastapi import APIRouter, Depends, Form, status

from app.api.deps import SessionDep
from app.core.security import create_access_token
from app.exception_handlers import documented_errors
from app.models.user import User
from app.schemas.auth import LoginRead, RegisterRequest
from app.schemas.user import UserRead
from app.services.auth import authenticate_user, register_user


class LoginForm:
    def __init__(
        self,
        username: str = Form(),
        password: str = Form(),
    ):
        self.username = username
        self.password = password


router = APIRouter(tags=["auth"], responses=documented_errors(HTTPStatus.UNPROCESSABLE_ENTITY))


@router.post(
    "/register",
    status_code=status.HTTP_201_CREATED,
    response_model=UserRead,
    responses=documented_errors(
        HTTPStatus.BAD_REQUEST,
        HTTPStatus.CONFLICT,
    ),
)
async def register(data: RegisterRequest, session: SessionDep) -> User:
    return await register_user(session, data)


@router.post(
    "/login",
    responses=documented_errors(
        HTTPStatus.BAD_REQUEST,
        HTTPStatus.UNAUTHORIZED,
    ),
)
async def login(
    form_data: Annotated[LoginForm, Depends()],
    session: SessionDep,
) -> LoginRead:
    user = await authenticate_user(
        session,
        form_data.username,
        form_data.password,
    )
    return LoginRead(
        access_token=create_access_token(user.id),
        user=UserRead.model_validate(user),
    )
