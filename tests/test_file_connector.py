"""FileConnector's Fingerprint: the file's modification time plus its size."""

import os
from pathlib import Path

from libai.connectors.files import FileConnector, FileConnectorConfig


async def fingerprints(folder: Path) -> dict[str, str | None]:
    connector = FileConnector(FileConnectorConfig(path=folder))
    return {record.key.source_id: record.fingerprint async for record in connector.fetch()}


async def test_every_file_has_a_fingerprint(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("first", encoding="utf-8")

    assert (await fingerprints(tmp_path))["a.txt"]


async def test_fingerprint_changes_when_a_file_is_modified(tmp_path: Path) -> None:
    edited, untouched = tmp_path / "edited.txt", tmp_path / "untouched.txt"
    edited.write_text("first version", encoding="utf-8")
    untouched.write_text("stays the same", encoding="utf-8")
    before = await fingerprints(tmp_path)

    edited.write_text("second version, longer", encoding="utf-8")

    after = await fingerprints(tmp_path)
    assert after["edited.txt"] != before["edited.txt"]
    assert after["untouched.txt"] == before["untouched.txt"]


async def test_fingerprint_changes_when_only_the_modification_time_does(tmp_path: Path) -> None:
    path = tmp_path / "touched.txt"
    path.write_text("same bytes", encoding="utf-8")
    os.utime(path, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    before = await fingerprints(tmp_path)

    os.utime(path, ns=(1_700_000_001_000_000_000, 1_700_000_001_000_000_000))

    assert (await fingerprints(tmp_path))["touched.txt"] != before["touched.txt"]
