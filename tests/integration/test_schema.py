import pytest
from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import AsyncEngine


async def test_migrated_schema_contains_required_tables(engine: AsyncEngine) -> None:
    expected_tables = {
        "users",
        "workspaces",
        "documents",
        "document_chunks",
        "chat_sessions",
        "workspace_chat_messages",
    }

    async with engine.connect() as connection:
        tables = await connection.run_sync(
            lambda sync_connection: inspect(sync_connection).get_table_names(schema="public")
        )

    assert expected_tables <= set(tables)


@pytest.mark.parametrize(
    ("table", "column", "parent_table"),
    [
        ("workspaces", "owner_id", "users"),
        ("documents", "workspace_id", "workspaces"),
        ("document_chunks", "workspace_id", "workspaces"),
        ("document_chunks", "document_id", "documents"),
        ("chat_sessions", "workspace_id", "workspaces"),
        ("chat_sessions", "user_id", "users"),
        ("workspace_chat_messages", "workspace_id", "workspaces"),
        ("workspace_chat_messages", "chat_id", "chat_sessions"),
    ],
)
async def test_migrated_schema_has_required_cascade_foreign_keys(
    engine: AsyncEngine, table: str, column: str, parent_table: str
) -> None:
    async with engine.connect() as connection:
        foreign_keys = await connection.run_sync(
            lambda sync_connection: inspect(sync_connection).get_foreign_keys(
                table, schema="public"
            )
        )

    assert any(
        key["constrained_columns"] == [column]
        and key["referred_table"] == parent_table
        and key["referred_columns"] == ["id"]
        and key.get("referred_schema") in (None, "public")
        and key.get("options", {}).get("ondelete") == "CASCADE"
        for key in foreign_keys
    ), f"Expected {table}.{column} to reference {parent_table}.id with ON DELETE CASCADE"
