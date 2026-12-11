import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import settings
from app.main import create_app

ALLOWED = "http://localhost:3000"


def _client(monkeypatch: pytest.MonkeyPatch, origins: list[str]) -> AsyncClient:
    monkeypatch.setattr(settings, "backend_cors_origins", origins)
    return AsyncClient(transport=ASGITransport(app=create_app()), base_url="http://test")


def _preflight(
    origin: str,
    method: str = "POST",
) -> dict[str, str]:
    return {
        "Origin": origin,
        "Access-Control-Request-Method": method,
        "Access-Control-Request-Headers": "Authorization",
    }


async def test_preflight_from_allowed_origin_allows_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _client(monkeypatch, [ALLOWED]) as client:
        response = await client.options("/api/v1/health", headers=_preflight(ALLOWED))

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == ALLOWED
    assert response.headers["access-control-allow-credentials"] == "true"


async def test_preflight_from_unknown_origin_gets_no_cors_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _client(monkeypatch, [ALLOWED]) as client:
        response = await client.options(
            "/api/v1/health", headers=_preflight("https://evil.example")
        )

    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


async def test_preflight_rejects_unlisted_method_and_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _client(monkeypatch, [ALLOWED]) as client:
        response = await client.options(
            "/api/v1/health",
            headers={
                "Origin": ALLOWED,
                "Access-Control-Request-Method": "PUT",
                "Access-Control-Request-Headers": "X-Custom",
            },
        )

    assert response.status_code == 400


async def test_no_cors_middleware_when_origins_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _client(monkeypatch, []) as client:
        response = await client.get("/api/v1/health", headers={"Origin": ALLOWED})

    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


async def test_preflight_allows_patch_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _client(monkeypatch, [ALLOWED]) as client:
        response = await client.options(
            "/api/v1/workspaces/test",
            headers=_preflight(ALLOWED, method="PATCH"),
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == ALLOWED
    assert "PATCH" in response.headers["access-control-allow-methods"]
