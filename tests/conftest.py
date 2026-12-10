import asyncio
import os
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

# Settings are read at import time. Env vars override `.env`, so only provide fallbacks
if not (Path(__file__).resolve().parents[1] / ".env").exists():
    os.environ.setdefault("POSTGRES_USER", "test")
    os.environ.setdefault("POSTGRES_PASSWORD", "test")
    os.environ.setdefault("POSTGRES_DB", "app")
    os.environ.setdefault("JWT_SECRET_KEY", "test-only-jwt-signing-key-at-least-32-bytes")

import pytest
from alembic import command
from alembic.config import Config
from httpx import ASGITransport, AsyncClient
from sqlalchemy import URL, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.api.deps import get_ai_service, get_storage
from app.core.config import settings
from app.main import app
from app.services.ai import StubAIService
from tests.fakes import FakeStorage

_SESSION_START = time.time()
ROOT = Path(__file__).resolve().parents[1]
LOCAL_DB_HOSTS = {"localhost", "127.0.0.1", "::1", "db", "postgres"}


def _test_db_name() -> str:
    return f"{settings.postgres_db}_test"


def _ensure_safe_target() -> None:
    """Refuse to create/drop databases on anything that is not a local dev/CI server."""
    if settings.environment == "production":
        pytest.exit("Refusing to run DB tests with ENVIRONMENT=production", returncode=2)
    if (
        settings.postgres_host not in LOCAL_DB_HOSTS
        and os.environ.get("ALLOW_REMOTE_TEST_DB") != "1"
    ):
        pytest.exit(
            f"Refusing to create/drop a test database on remote host {settings.postgres_host!r}. "
            "Set ALLOW_REMOTE_TEST_DB=1 if you really mean it.",
            returncode=2,
        )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    tests_root = config.rootpath / "tests"
    for item in items:
        kind = item.path.relative_to(tests_root).parts[0]
        if kind in {"unit", "integration", "rag"}:
            item.add_marker(getattr(pytest.mark, kind))


@pytest.hookimpl(trylast=True)
def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter, config: pytest.Config
) -> None:
    """Finish the run with a link to the HTML coverage report when regenerated."""
    index = config.rootpath / "htmlcov" / "index.html"
    if index.exists() and index.stat().st_mtime >= _SESSION_START:
        terminalreporter.write_sep("=", "HTML coverage report")
        terminalreporter.write_line(index.as_uri())


@pytest.fixture
def fake_storage() -> FakeStorage:
    return FakeStorage()


@pytest.fixture
def fake_ai() -> StubAIService:
    return StubAIService()


@pytest.fixture(autouse=True)
def _override_external_services(
    fake_storage: FakeStorage, fake_ai: StubAIService
) -> Iterator[None]:
    """Every test gets fakes by default, so nothing can reach real storage or the AI service."""
    app.dependency_overrides[get_storage] = lambda: fake_storage
    app.dependency_overrides[get_ai_service] = lambda: fake_ai
    try:
        yield
    finally:
        app.dependency_overrides.pop(get_storage, None)
        app.dependency_overrides.pop(get_ai_service, None)


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.fixture(scope="session")
async def test_database_url() -> AsyncIterator[URL]:
    """Dedicated throw-away database; dev/prod data is never touched."""
    _ensure_safe_target()
    name = _test_db_name()
    admin = create_async_engine(
        settings.database_url.set(database="postgres"), isolation_level="AUTOCOMMIT"
    )
    try:
        try:
            async with admin.connect() as conn:
                await conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
                await conn.execute(text(f'CREATE DATABASE "{name}"'))
        except (OSError, DBAPIError) as exc:
            pytest.exit(
                f"PostgreSQL is not reachable at {settings.postgres_host}:{settings.postgres_port} "
                f"({type(exc).__name__}). Start it with `docker compose up -d db` "
                "and check POSTGRES_* in .env. Use `pytest tests/unit --no-cov` to skip DB tests.",
                returncode=2,
            )
        yield settings.database_url.set(database=name)
        async with admin.connect() as conn:
            await conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    finally:
        await admin.dispose()


@pytest.fixture(scope="session")
async def engine(test_database_url: URL) -> AsyncIterator[AsyncEngine]:
    """Engine on the throw-away test DB with schema built by real Alembic migrations."""
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.attributes["database_url"] = test_database_url
    cfg.attributes["configure_logger"] = False
    await asyncio.to_thread(command.upgrade, cfg, "head")
    engine = create_async_engine(test_database_url)
    yield engine
    await engine.dispose()


@pytest.fixture
async def db_session(engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """Session inside an outer transaction rolled back after each test."""
    async with engine.connect() as conn:
        outer = await conn.begin()
        session = AsyncSession(
            bind=conn,
            expire_on_commit=False,
            autoflush=False,
            join_transaction_mode="create_savepoint",
        )
        try:
            yield session
        finally:
            await session.close()
            await outer.rollback()


@pytest.fixture
def worker_session(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> async_sessionmaker[AsyncSession]:
    """Session factory bound to the active test transaction so background workers stay isolated."""
    factory = async_sessionmaker(
        db_session.bind,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )
    monkeypatch.setattr("app.services.document.SessionLocal", factory)
    return factory
