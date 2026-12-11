"""Connector for a folder of files on the local disk."""

from __future__ import annotations

import asyncio
import mimetypes
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

from libai.core import BaseComponent, ComponentConfig, Provenance, Record, RecordKey


class FileConnectorConfig(ComponentConfig):
    name: str = "files"  # the Source name every Record from this folder carries
    path: Path
    pattern: str = "**/*.txt"


class FileConnector(BaseComponent[FileConnectorConfig]):
    """Yields one Record per matching file; the source id is its relative path.

    The Fingerprint is the file's modification time (in nanoseconds) and size.
    Both come from one `stat` call, so an unchanged file is skipped without
    being read. On a filesystem with coarse timestamps, an edit that keeps the
    size and lands in the same tick goes unnoticed: the price of not hashing.
    """

    @property
    def source(self) -> str:
        return self.config.name

    async def fetch(self) -> AsyncIterator[Record]:
        root = self.config.path
        if not root.is_dir():
            raise FileNotFoundError(f"Source folder does not exist: {root}")
        for path in sorted(p for p in root.glob(self.config.pattern) if p.is_file()):
            stat = path.stat()
            yield Record(
                key=RecordKey(
                    source=self.source,
                    source_id=path.relative_to(root).as_posix(),
                ),
                content_ref=path.resolve().as_uri(),
                mime_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                fingerprint=f"{stat.st_mtime_ns}-{stat.st_size}",
                metadata={"path": str(path), "size": stat.st_size},
                provenance=Provenance(fetched_at=datetime.now(UTC), fetched_by="files"),
            )

    async def load(self, record: Record) -> bytes:
        parsed = urlparse(record.content_ref)
        if parsed.scheme != "file":
            raise ValueError(f"Not a file:// reference: {record.content_ref}")
        path = Path(url2pathname(parsed.path))
        return await asyncio.to_thread(path.read_bytes)
