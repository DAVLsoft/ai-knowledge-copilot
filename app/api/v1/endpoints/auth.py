from http import HTTPStatus
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Request, Response, status
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyCookie

from app.api.deps import CurrentUser, SessionDep
from app.core.config import settings
from app.core.errors import UnauthorizedError
from app.exception_handlers import documented_errors
from app.models.user import User
from app.schemas.auth import LoginRead, Password, RegisterRequest, TokenRead
from app.schemas.user import UserRead
from app.services.auth import (
    authenticate_user,
    create_auth_session,
    refresh_auth_session,
    register_user,
    revoke_auth_session_by_refresh_token,
)
from app.services.rate_limit import enforce_rate_limit

refresh_cookie_scheme = APIKeyCookie(
    name="refresh_token",
    scheme_name="RefreshTokenCookie",
    auto_error=False,
)


class LoginForm:
    def __init__(
        self,
        username: Annotated[str, Form()],
        password: Annotated[Password, Form()],
    ):
        self.username = username
        self.password = password


router = APIRouter(tags=["auth"], responses=documented_errors(HTTPStatus.UNPROCESSABLE_ENTITY))


def set_refresh_cookie(response: Response, refresh_token: str) -> None:
    response.set_cookie(
        key="refresh_token",
        value=refresh_token,
        httponly=True,
        secure=settings.auth_refresh_cookie_secure,
        samesite=settings.auth_refresh_cookie_samesite,
        path=settings.auth_refresh_cookie_path,
        max_age=settings.refresh_cookie_max_age,
    )


def clear_refresh_cookie(response: Response) -> None:
    response.delete_cookie(
        key="refresh_token",
        path=settings.auth_refresh_cookie_path,
        secure=settings.auth_refresh_cookie_secure,
        httponly=True,
        samesite=settings.auth_refresh_cookie_samesite,
    )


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
    response: Response,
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
        form_data.password.get_secret_value(),
    )

    token_pair = await create_auth_session(session, user)

    set_refresh_cookie(response, token_pair.refresh_token)

    return LoginRead(
        access_token=token_pair.access_token,
        expires_in=token_pair.expires_in,
        user=UserRead.model_validate(user),
    )


@router.post(
    "/refresh",
    response_model=TokenRead,  # noqa: FAST001 -- Keep explicit API response contract.
    responses=documented_errors(
        HTTPStatus.UNAUTHORIZED,
        HTTPStatus.TOO_MANY_REQUESTS,
        include_bearer_challenge=False,
    ),
)
async def refresh(
    refresh_token: Annotated[
        str | None,
        Depends(refresh_cookie_scheme),
    ],
    response: Response,
    session: SessionDep,
    request: Request,
) -> TokenRead:
    client_ip = request.client.host if request.client else "unknown"

    await enforce_rate_limit(
        session=session,
        key=f"refresh:{client_ip}",
        limit=settings.auth_refresh_rate_limit,
        window_seconds=settings.auth_rate_limit_window_seconds,
    )

    if not refresh_token:
        raise UnauthorizedError(
            "Refresh token is missing",
            include_bearer_challenge=False,
        )

    token_pair = await refresh_auth_session(
        session=session,
        refresh_token=refresh_token,
    )

    set_refresh_cookie(response, token_pair.refresh_token)

    return TokenRead(
        access_token=token_pair.access_token,
        expires_in=token_pair.expires_in,
    )


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    responses=documented_errors(
        HTTPStatus.UNAUTHORIZED,
        include_bearer_challenge=False,
    ),
)
async def logout(
    refresh_token: Annotated[
        str | None,
        Depends(refresh_cookie_scheme),
    ],
    session: SessionDep,
    response: Response,
) -> Response:
    if not refresh_token:
        raise UnauthorizedError(
            "Refresh token is missing",
            include_bearer_challenge=False,
        )

    try:
        await revoke_auth_session_by_refresh_token(
            session=session,
            refresh_token=refresh_token,
        )
    except UnauthorizedError as exc:
        error_response = JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=exc.headers,
        )
        clear_refresh_cookie(error_response)
        return error_response

    clear_refresh_cookie(response)
    response.status_code = status.HTTP_204_NO_CONTENT
    return response


@router.get(
    "/auth/me",
    response_model=UserRead,
    responses=documented_errors(HTTPStatus.UNAUTHORIZED),
)
async def get_me(current_user: CurrentUser) -> User:
    return current_user
