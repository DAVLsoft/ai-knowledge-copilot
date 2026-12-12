import logging
import re
import traceback
from collections.abc import Mapping

from app.middleware.request_id import (
    request_id_var,
    request_method_var,
    request_path_var,
    request_status_code_var,
)

SENSITIVE_PATTERN = re.compile(
    r"""(?ix)
    (["']?\b(?:password|passwd|access_token|refresh_token|token|
    api[_-]?key|secret|cookie|set-cookie)\b["']?\s*[:=]\s*)
    (?:
        "(?:\\.|[^"])*"
        |
        '(?:\\.|[^'])*'
        |
        [^\s,;}&]+
    )
    """
)

AUTHORIZATION_PATTERN = re.compile(
    r"""(?ix)
    (["']?\bauthorization\b["']?\s*[:=]\s*)
    (?:"(?:\\.|[^"])*"|'(?:\\.|[^'])*'|(?:bearer\s+)?[^\s,;}&]+)
    """
)

SENSITIVE_FIELD_MARKERS = (
    "password",
    "passwd",
    "accesstoken",
    "refreshtoken",
    "token",
    "apikey",
    "secret",
    "cookie",
    "authorization",
)

STANDARD_LOG_RECORD_ATTRS = frozenset(logging.makeLogRecord({}).__dict__)


def is_sensitive_field(name: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", name.casefold())
    return any(marker in normalized for marker in SENSITIVE_FIELD_MARKERS)


def redact_extra_value(value: object) -> object:
    if isinstance(value, str):
        return redact_sensitive_data(value)

    if isinstance(value, Mapping):
        return {
            key: "[REDACTED]" if is_sensitive_field(str(key)) else redact_extra_value(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [redact_extra_value(item) for item in value]

    if isinstance(value, tuple):
        return tuple(redact_extra_value(item) for item in value)

    return value


def redact_sensitive_data(value: str) -> str:
    """Mask sensitive values in log messages."""
    value = AUTHORIZATION_PATTERN.sub(r"\1[REDACTED]", value)
    return SENSITIVE_PATTERN.sub(r"\1[REDACTED]", value)


class SecretRedactionFilter(logging.Filter):
    """Redact sensitive information from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()

        if record.exc_info:
            message += "\n" + "".join(traceback.format_exception(*record.exc_info))
            record.exc_info = None
            record.exc_text = None

        if record.exc_text:
            message += "\n" + record.exc_text
            record.exc_text = None

        if record.stack_info:
            message += "\n" + record.stack_info
            record.stack_info = None

        record.msg = redact_sensitive_data(message)
        record.args = ()

        for name, value in tuple(record.__dict__.items()):
            if name in STANDARD_LOG_RECORD_ATTRS:
                continue

            record.__dict__[name] = (
                "[REDACTED]" if is_sensitive_field(name) else redact_extra_value(value)
            )

        return True


class RequestContextFilter(logging.Filter):
    """Attach HTTP request context to log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        request_id = request_id_var.get()
        method = request_method_var.get()
        path = request_path_var.get()
        status_code = request_status_code_var.get()

        if request_id != "-" or not hasattr(record, "request_id"):
            record.request_id = request_id

        if method != "-" or not hasattr(record, "method"):
            record.method = method

        if path != "-" or not hasattr(record, "path"):
            record.path = path

        if status_code is not None or not hasattr(record, "status_code"):
            record.status_code = status_code if status_code is not None else "-"

        return True


def configure_logging() -> None:
    """Configure structured logging with security and request context filters."""
    root_logger = logging.getLogger()

    if not root_logger.handlers:
        logging.basicConfig(level=logging.INFO)

    formatter = logging.Formatter(
        fmt=(
            "%(asctime)s %(levelname)s "
            "request_id=%(request_id)s "
            "method=%(method)s "
            "path=%(path)s "
            "status_code=%(status_code)s "
            "%(name)s: %(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    loggers = [root_logger]
    loggers.extend(
        logger
        for logger in logging.Logger.manager.loggerDict.values()
        if isinstance(logger, logging.Logger)
    )

    for logger in loggers:
        for handler in logger.handlers:
            if not any(
                isinstance(log_filter, SecretRedactionFilter) for log_filter in handler.filters
            ):
                handler.addFilter(SecretRedactionFilter())

            if not any(
                isinstance(log_filter, RequestContextFilter) for log_filter in handler.filters
            ):
                handler.addFilter(RequestContextFilter())

            handler.setFormatter(formatter)
