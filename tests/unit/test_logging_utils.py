import logging
import sys

import pytest

from app.core.logging_utils import SecretRedactionFilter, configure_logging, redact_sensitive_data
from app.middleware.request_id import (
    request_id_var,
    request_method_var,
    request_path_var,
    request_status_code_var,
)

REDACTED_VALUE = "[REDACTED]"


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "password=SuperSecret123",
            "password=[REDACTED]",
        ),
        (
            'api_key="VerySecretKey"',
            "api_key=[REDACTED]",
        ),
        (
            "access_token=abc123 refresh_token=xyz789",
            "access_token=[REDACTED] refresh_token=[REDACTED]",
        ),
        (
            "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9",
            "Authorization: [REDACTED]",
        ),
        (
            "cookie=session_secret",
            "cookie=[REDACTED]",
        ),
        (
            "User authentication successful",
            "User authentication successful",
        ),
        (
            "GET /api/v1/health status_code=200",
            "GET /api/v1/health status_code=200",
        ),
    ],
)
def test_redact_sensitive_data(
    message: str,
    expected: str,
) -> None:
    assert redact_sensitive_data(message) == expected


def test_redact_multiple_secrets_in_message() -> None:
    message = "Login failed: username=admin, password=secret123, token=abc456"

    result = redact_sensitive_data(message)

    assert "secret123" not in result
    assert "abc456" not in result
    assert "password=[REDACTED]" in result
    assert "token=[REDACTED]" in result


def test_redact_does_not_modify_original_message() -> None:
    message = "password=secret123"

    redact_sensitive_data(message)

    assert message == "password=secret123"


def test_filter_redacts_formatted_arguments() -> None:
    record = logging.LogRecord(
        name="test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Login failed: password=%s",
        args=("SuperSecret123",),
        exc_info=None,
    )

    log_filter = SecretRedactionFilter()

    assert log_filter.filter(record) is True
    assert record.getMessage() == "Login failed: password=[REDACTED]"
    assert record.args == ()


def test_filter_redacts_json_secrets() -> None:
    record = logging.LogRecord(
        name="test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg='{"password": "secret123", "token": "abc456"}',
        args=(),
        exc_info=None,
    )

    SecretRedactionFilter().filter(record)

    assert "secret123" not in record.getMessage()
    assert "abc456" not in record.getMessage()
    assert "[REDACTED]" in record.getMessage()


def test_filter_redacts_exception_traceback() -> None:
    try:
        raise RuntimeError("Database failed: password=SuperSecret123")
    except RuntimeError:
        exc_info = sys.exc_info()

    record = logging.LogRecord(
        name="test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Unhandled exception",
        args=(),
        exc_info=exc_info,
    )

    SecretRedactionFilter().filter(record)

    message = record.getMessage()

    assert "SuperSecret123" not in message
    assert "password=[REDACTED]" in message
    assert record.exc_info is None


def test_configure_logging_attaches_redaction_filter() -> None:
    logger = logging.getLogger("test.secret_redaction")
    handler = logging.StreamHandler()

    logger.addHandler(handler)

    try:
        configure_logging()

        assert any(isinstance(log_filter, SecretRedactionFilter) for log_filter in handler.filters)

        configure_logging()

        assert (
            sum(isinstance(log_filter, SecretRedactionFilter) for log_filter in handler.filters)
            == 1
        )

    finally:
        logger.removeHandler(handler)
        handler.close()


def test_filter_redacts_sensitive_extra_fields() -> None:
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Authentication event",
        args=(),
        exc_info=None,
    )

    record.__dict__.update(
        {
            "password": "SuperSecret123",
            "request_id": "req-123",
            "headers": {
                "Authorization": "Bearer secret-token",
                "X-Request-ID": "req-123",
            },
        }
    )

    SecretRedactionFilter().filter(record)

    assert record.__dict__["password"] == REDACTED_VALUE
    assert record.__dict__["request_id"] == "req-123"
    assert record.__dict__["headers"]["Authorization"] == REDACTED_VALUE
    assert record.__dict__["headers"]["X-Request-ID"] == "req-123"


def test_filter_redacts_nested_extra_fields() -> None:
    original_user = {
        "api_key": "secret-key",
        "name": "Alex",
    }

    original_context = {
        "user": original_user,
        "metadata": [
            {"refresh_token": "refresh-secret"},
        ],
    }
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Request completed",
        args=(),
        exc_info=None,
    )

    record.__dict__["context"] = original_context

    SecretRedactionFilter().filter(record)

    context = record.__dict__["context"]

    assert context["user"]["api_key"] == REDACTED_VALUE
    assert context["user"]["name"] == "Alex"
    assert context["metadata"][0]["refresh_token"] == REDACTED_VALUE

    assert original_user["api_key"] == "secret-key"


def test_request_context_filter_adds_context() -> None:
    from app.core.logging_utils import RequestContextFilter

    tokens = (
        request_id_var.set("req-123"),
        request_method_var.set("POST"),
        request_path_var.set("/api/v1/workspaces"),
        request_status_code_var.set(201),
    )

    try:
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Request completed",
            args=(),
            exc_info=None,
        )

        assert RequestContextFilter().filter(record) is True

        assert record.__dict__["request_id"] == "req-123"
        assert record.__dict__["method"] == "POST"
        assert record.__dict__["path"] == "/api/v1/workspaces"
        assert record.__dict__["status_code"] == 201

    finally:
        request_id_var.reset(tokens[0])
        request_method_var.reset(tokens[1])
        request_path_var.reset(tokens[2])
        request_status_code_var.reset(tokens[3])


def test_configure_logging_sets_request_context_formatter() -> None:
    logger = logging.getLogger("test.request_context_formatter")
    handler = logging.StreamHandler()

    logger.addHandler(handler)

    try:
        configure_logging()

        assert handler.formatter is not None

        formatted = handler.formatter._fmt

        assert formatted is not None
        assert "%(request_id)s" in formatted
        assert "%(method)s" in formatted
        assert "%(path)s" in formatted
        assert "%(status_code)s" in formatted

    finally:
        logger.removeHandler(handler)
        handler.close()
