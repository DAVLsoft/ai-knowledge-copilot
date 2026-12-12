import asyncio
from pathlib import Path
from typing import BinaryIO, Protocol


class StorageBackend(Protocol):
    """File storage used for uploaded documents. Keys are relative, '/'-separated paths."""

    async def save(self, key: str, data: bytes) -> None: ...

    async def read(self, key: str) -> bytes:
        """Raise FileNotFoundError if the key does not exist."""
        ...

    async def open(self, key: str) -> BinaryIO: ...

    async def delete(self, key: str) -> None: ...

    async def exists(self, key: str) -> bool: ...


class LocalStorage:
    def __init__(self, root: Path) -> None:
        self.raw_root = root
        self._root = root.resolve()

    def validate(self, path: Path) -> Path:
        if path == self._root or not path.is_relative_to(self._root):
            raise ValueError("Storage key escapes the storage root")
        return path

    def _path(self, key: str) -> Path:
        key_path = Path(key)
        if key_path.is_absolute():
            return self.validate(key_path.resolve())

        candidate = self.validate((self._root / key_path).resolve())

        if not self.raw_root.is_absolute() and not candidate.exists():
            legacy_candidate = key_path.resolve()
            if (
                legacy_candidate != self._root
                and legacy_candidate.is_relative_to(self._root)
                and legacy_candidate.exists()
            ):
                return legacy_candidate

        return candidate

    def get_path(self, key: str) -> Path:
        return self._path(key)

    async def save(self, key: str, data: bytes) -> None:
        path = self._path(key)

        def _write() -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

        await asyncio.to_thread(_write)

    async def read(self, key: str) -> bytes:
        return await asyncio.to_thread(self._path(key).read_bytes)

    async def delete(self, key: str) -> None:
        await asyncio.to_thread(self._path(key).unlink, missing_ok=True)

    async def exists(self, key: str) -> bool:
        return await asyncio.to_thread(self._path(key).is_file)

    async def open(self, key: str) -> BinaryIO:
        path = self._path(key)
        return await asyncio.to_thread(path.open, "rb")
