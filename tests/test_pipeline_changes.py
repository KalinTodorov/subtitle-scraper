"""An Ingestion Run reacts to how a Record changed: not at all, in its Content, or gone."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from test_pipeline_skip import Run, files, folder_with_two_files

from libai.core import Connector, Record


def touch(path: Path) -> None:
    """Give a file a new modification time without changing what it holds."""
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))


async def test_touching_a_file_does_not_re_embed_it(tmp_path: Path) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"
    await Run(files(folder), state).pipeline.run()
    touch(folder / "roads.txt")

    second = Run(files(folder), state)
    summary = await second.pipeline.run()

    assert (summary.records, summary.skipped, summary.same_content) == (2, 1, 1)
    assert summary.ingested == 0
    assert second.embedder.embedded == 0, "unchanged Content must not be chunked or embedded"

    third = await Run(files(folder), state).pipeline.run()
    assert third.skipped == 2, "the touched file's new Fingerprint must have been stored"


async def test_editing_a_file_replaces_its_chunks(tmp_path: Path) -> None:
    folder, state, index = folder_with_two_files(tmp_path), tmp_path / "state.db", tmp_path / "i"
    roads = folder / "roads.txt"
    roads.write_text("Rural roads cut travel time. " * 4, encoding="utf-8")  # several Chunks
    await Run(files(folder), state, index).pipeline.run()
    roads.write_text("Rural roads now reach every village.", encoding="utf-8")

    summary = await Run(files(folder), state, index).pipeline.run()
    assert (summary.ingested, summary.chunks) == (1, 1)

    hits = await Run(files(folder), state, index).pipeline.search("rural roads", k=100)
    texts = [hit.chunk.text for hit in hits if hit.chunk.key.source_id == "roads.txt"]
    assert texts == ["Rural roads now reach every village."], "no stale text, no duplicates"


async def sources_searched(run: Run) -> set[str]:
    """The source ids of every Chunk the Run's Sink holds."""
    hits = await run.pipeline.search("rural roads boro rice harvest", k=100)
    return {hit.chunk.key.source_id for hit in hits}


async def test_a_file_deleted_from_the_source_is_removed(tmp_path: Path) -> None:
    folder, state, index = folder_with_two_files(tmp_path), tmp_path / "state.db", tmp_path / "i"
    await Run(files(folder), state, index).pipeline.run()
    (folder / "rice.txt").unlink()

    summary = await Run(files(folder), state, index).pipeline.run()

    assert (summary.records, summary.removed) == (1, 1)
    assert await sources_searched(Run(files(folder), state, index)) == {"roads.txt"}
    again = await Run(files(folder), state, index).pipeline.run()
    assert again.removed == 0, "a removed Record is forgotten by the StateStore too"


class BrokenConnector:
    """Yields the first Record of a folder, then fails as an unreachable API would."""

    def __init__(self, inner: Connector) -> None:
        self.inner = inner

    @property
    def source(self) -> str:
        return self.inner.source

    async def fetch(self) -> AsyncIterator[Record]:
        async for record in self.inner.fetch():
            yield record
            raise ConnectionError("Source went away")

    async def load(self, record: Record) -> bytes:
        return await self.inner.load(record)


async def test_a_fetch_that_fails_removes_nothing(tmp_path: Path) -> None:
    folder, state, index = folder_with_two_files(tmp_path), tmp_path / "state.db", tmp_path / "i"
    await Run(files(folder), state, index).pipeline.run()

    with pytest.raises(ConnectionError):
        await Run(BrokenConnector(files(folder)), state, index).pipeline.run()

    assert await sources_searched(Run(files(folder), state, index)) == {"rice.txt", "roads.txt"}
