from pathlib import Path

import pytest

from app.services.storage import LocalStorage


async def test_local_storage_supports_legacy_absolute_paths(
    tmp_path: Path,
) -> None:
    root = tmp_path / "uploads"
    root.mkdir()

    legacy_file = root / "documents" / "legacy.txt"
    legacy_file.parent.mkdir(parents=True)
    legacy_file.write_bytes(b"legacy content")

    storage = LocalStorage(root)
    legacy_key = str(legacy_file)

    assert storage.get_path(legacy_key) == legacy_file.resolve()
    assert await storage.exists(legacy_key)
    assert await storage.read(legacy_key) == b"legacy content"

    await storage.save(legacy_key, b"updated content")
    assert await storage.read(legacy_key) == b"updated content"

    await storage.delete(legacy_key)
    assert not await storage.exists(legacy_key)


async def test_local_storage_supports_legacy_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    legacy_file = Path("uploads") / "documents" / "legacy.txt"
    legacy_file.parent.mkdir(parents=True)
    legacy_file.write_bytes(b"legacy content")

    storage = LocalStorage(Path("uploads"))
    legacy_key = "uploads/documents/legacy.txt"

    assert storage.get_path(legacy_key) == legacy_file.resolve()
    assert await storage.exists(legacy_key)
    assert await storage.read(legacy_key) == b"legacy content"

    await storage.save(legacy_key, b"updated content")
    assert await storage.read(legacy_key) == b"updated content"

    await storage.delete(legacy_key)
    assert not await storage.exists(legacy_key)


async def test_local_storage_rejects_absolute_path_outside_root(
    tmp_path: Path,
) -> None:
    root = tmp_path / "uploads"
    root.mkdir()

    outside_file = tmp_path / "outside.txt"
    storage = LocalStorage(root)

    with pytest.raises(ValueError, match="escapes"):
        storage.get_path(str(outside_file))

    with pytest.raises(ValueError, match="escapes"):
        await storage.save(str(outside_file), b"malicious content")


async def test_local_storage_rejects_path_traversal(
    tmp_path: Path,
) -> None:
    storage = LocalStorage(tmp_path / "uploads")

    with pytest.raises(ValueError, match="escapes"):
        storage.get_path("../outside.txt")
