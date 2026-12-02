from http import HTTPStatus
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Request, status

from app.api.deps import CurrentAuth, CurrentUser, SessionDep
from app.core.config import settings
from app.exception_handlers import documented_errors
from app.models.user import User
from app.schemas.auth import LoginRead, RefreshRequest, RegisterRequest, TokenRead
from app.schemas.user import UserRead
from app.services.auth import (
    authenticate_user,
    create_auth_session,
    refresh_auth_session,
    register_user,
    revoke_auth_session,
)
from app.services.rate_limit import enforce_rate_limit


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
        HTTPStatus.TOO_MANY_REQUESTS,
    ),
)
async def register(
    data: RegisterRequest,
    session: SessionDep,
    request: Request,
) -> User:
    client_ip = request.client.host if request.client else "unknown"

    await enforce_rate_limit(
        session,
        key=f"register:{client_ip}",
        limit=settings.auth_register_rate_limit,
        window_seconds=settings.auth_rate_limit_window_seconds,
    )

    return await register_user(session, data)


@router.post(
    "/login",
    response_model=LoginRead,  # noqa: FAST001 -- Keep explicit API response contract.
    responses=documented_errors(
        HTTPStatus.BAD_REQUEST,
        HTTPStatus.UNAUTHORIZED,
        HTTPStatus.TOO_MANY_REQUESTS,
    ),
)
async def login(
    form_data: Annotated[LoginForm, Depends()],
    session: SessionDep,
    request: Request,
) -> LoginRead:
    client_ip = request.client.host if request.client else "unknown"

    await enforce_rate_limit(
        session,
        key=f"login:{client_ip}",
        limit=settings.auth_login_rate_limit,
        window_seconds=settings.auth_rate_limit_window_seconds,
    )

    user = await authenticate_user(
        session,
        form_data.username,
        form_data.password,
    )

    token_pair = await create_auth_session(session, user)

    return LoginRead(
        access_token=token_pair.access_token,
        refresh_token=token_pair.refresh_token,
        expires_in=token_pair.expires_in,
        user=UserRead.model_validate(user),
    )


@router.post(
    "/refresh",
    response_model=TokenRead,  # noqa: FAST001 -- Keep explicit API response contract.
    responses=documented_errors(HTTPStatus.UNAUTHORIZED),
)
async def refresh(
    data: RefreshRequest,
    session: SessionDep,
) -> TokenRead:
    token_pair = await refresh_auth_session(
        session=session,
        refresh_token=data.refresh_token,
    )

    return TokenRead(
        access_token=token_pair.access_token,
        refresh_token=token_pair.refresh_token,
        expires_in=token_pair.expires_in,
    )


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    responses=documented_errors(HTTPStatus.UNAUTHORIZED),
)
async def logout(
    auth: CurrentAuth,
    session: SessionDep,
) -> None:
    await revoke_auth_session(
        session=session,
        user_id=auth.user.id,
        session_id=auth.session_id,
    )


@router.get(
    "/auth/me",
    response_model=UserRead,
    responses=documented_errors(HTTPStatus.UNAUTHORIZED),
)
async def get_me(current_user: CurrentUser) -> User:
    return current_user
