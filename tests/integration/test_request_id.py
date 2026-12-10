import logging
from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import settings
from app.core.logging_utils import configure_logging
from app.main import app, create_app


async def test_request_id_preserves_incoming_header(client: AsyncClient) -> None:
    request_id = "integration-test-123"

    response = await client.get(
        "/api/v1/health",
        headers={"X-Request-ID": request_id},
    )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == request_id


async def test_request_id_generates_uuid_when_missing(client: AsyncClient) -> None:
    response = await client.get("/api/v1/health")

    assert response.status_code == 200

    request_id = response.headers["X-Request-ID"]
    parsed_id = UUID(request_id)

    assert parsed_id.version == 4


async def test_request_id_is_returned_on_404(client: AsyncClient) -> None:
    response = await client.get("/api/v1/non-existent-endpoint")

    assert response.status_code == 404
    assert response.headers.get("X-Request-ID")


async def test_request_id_is_returned_on_500() -> None:
    async def raise_error() -> None:
        raise RuntimeError("Test internal error")

    route_path = "/api/v1/test-request-id-error"

    app.add_api_route(
        route_path,
        raise_error,
        methods=["GET"],
    )

    request_id = "integration-error-123"

    try:
        transport = ASGITransport(
            app=app,
            raise_app_exceptions=False,
        )

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as test_client:
            response = await test_client.get(
                route_path,
                headers={"X-Request-ID": request_id},
            )

        assert response.status_code == 500
        assert response.headers.get("X-Request-ID") == request_id

    finally:
        app.router.routes[:] = [
            route for route in app.router.routes if getattr(route, "path", None) != route_path
        ]


async def test_request_logging_does_not_expose_secrets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "test-" + "secret-value"
    request_id = "logging-secret-123"

    async def raise_error() -> None:
        raise RuntimeError(f"Authentication failed: password={secret}")

    route_path = "/api/v1/test-secret-logging"

    app.add_api_route(
        route_path,
        raise_error,
        methods=["GET"],
    )

    configure_logging()
    caplog.set_level(logging.INFO)

    try:
        transport = ASGITransport(
            app=app,
            raise_app_exceptions=False,
        )

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as test_client:
            response = await test_client.get(
                route_path,
                headers={"X-Request-ID": request_id},
            )

        assert response.status_code == 500
        assert response.headers["X-Request-ID"] == request_id

        error_records = [
            record
            for record in caplog.records
            if record.name == "app.exception_handlers" and record.levelno == logging.ERROR
        ]

        assert len(error_records) == 1

        record = error_records[0]

        assert secret not in record.getMessage()
        assert "password=[REDACTED]" in record.getMessage()
        assert record.__dict__["request_id"] == request_id
        assert record.__dict__["method"] == "GET"
        assert record.__dict__["path"] == route_path
        assert record.__dict__["status_code"] == 500

    finally:
        app.router.routes[:] = [
            route for route in app.router.routes if getattr(route, "path", None) != route_path
        ]


async def test_request_logging_includes_context_for_successful_request(
    client: AsyncClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    configure_logging()
    caplog.set_level(logging.INFO, logger="app.middleware.request_id")

    request_id = "logging-success-123"

    response = await client.get(
        "/api/v1/health",
        headers={"X-Request-ID": request_id},
    )

    assert response.status_code == 200

    request_logs = [
        record
        for record in caplog.records
        if record.name == "app.middleware.request_id"
        and record.getMessage() == "HTTP request completed"
    ]

    assert len(request_logs) == 1

    record = request_logs[0]

    assert record.__dict__["request_id"] == request_id
    assert record.__dict__["method"] == "GET"
    assert record.__dict__["path"] == "/api/v1/health"
    assert record.__dict__["status_code"] == 200


async def test_request_logging_includes_context_for_404(
    client: AsyncClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    configure_logging()
    caplog.set_level(logging.INFO, logger="app.middleware.request_id")

    request_id = "logging-404-123"

    response = await client.get(
        "/api/v1/non-existent-endpoint",
        headers={"X-Request-ID": request_id},
    )

    assert response.status_code == 404

    request_logs = [
        record
        for record in caplog.records
        if record.name == "app.middleware.request_id"
        and record.getMessage() == "HTTP request completed"
    ]

    assert len(request_logs) == 1

    record = request_logs[0]

    assert record.__dict__["request_id"] == request_id
    assert record.__dict__["method"] == "GET"
    assert record.__dict__["path"] == "/api/v1/non-existent-endpoint"
    assert record.__dict__["status_code"] == 404


async def test_request_id_is_returned_on_cors_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    origin = "http://localhost:3000"

    monkeypatch.setattr(settings, "backend_cors_origins", [origin])

    test_app = create_app()

    transport = ASGITransport(app=test_app)

    async with AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as test_client:
        response = await test_client.options(
            "/api/v1/health",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin

    request_id = response.headers.get("X-Request-ID")
    assert request_id is not None
    assert UUID(request_id).version == 4
