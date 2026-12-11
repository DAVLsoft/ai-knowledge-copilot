from http import HTTPStatus

from fastapi import HTTPException


class AppError(Exception):
    pass


class BadRequestError(AppError):
    pass


class UnauthorizedError(AppError, HTTPException):
    def __init__(
        self,
        message: str,
        *,
        include_bearer_challenge: bool = True,
    ) -> None:
        headers = {"WWW-Authenticate": "Bearer"} if include_bearer_challenge else None

        super().__init__(
            status_code=HTTPStatus.UNAUTHORIZED,
            detail=message,
            headers=headers,
        )


class ForbiddenError(AppError):
    pass


class NotFoundError(AppError):
    pass


class ConflictError(AppError):
    pass


class UserAlreadyExistsError(ConflictError):
    pass


class WorkspaceQuotaExceededError(ConflictError):
    pass


class DocumentQuotaExceededError(ConflictError):
    pass


class ChatQuotaExceededError(ConflictError):
    pass


class UnprocessableEntityError(AppError):
    pass


class BadGatewayError(AppError):
    pass


class ServiceUnavailableError(AppError):
    pass


class GatewayTimeoutError(AppError):
    pass


class WorkspaceNotFoundError(NotFoundError):
    pass


class DocumentNotFoundError(NotFoundError):
    pass


class UnsupportedFileTypeError(BadRequestError):
    pass


class FileTooLargeError(AppError):
    pass


class RateLimitExceededError(AppError):
    pass


class ChatRateLimitExceededError(RateLimitExceededError):
    def __init__(self, retry_after: int) -> None:
        super().__init__("Too many requests. Try again later.")
        self.retry_after = retry_after
