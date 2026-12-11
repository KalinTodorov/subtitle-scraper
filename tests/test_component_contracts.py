"""Every built-in implementation runs the contract suite of the Protocol it implements."""

from __future__ import annotations

from pathlib import Path

import pytest
from pdfs import make_pdf

from libai.chunkers.fixed import FixedSizeChunker, FixedSizeChunkerConfig
from libai.connectors.files import FileConnector, FileConnectorConfig
from libai.core import Chunker, Connector, Embedder, Extractor, Record, Sink, StateStore
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.extractors.pdf import PdfExtractor, PdfExtractorConfig
from libai.extractors.pymupdf import PyMuPdfExtractor, PyMuPdfExtractorConfig
from libai.extractors.router import ExtractorRouter
from libai.extractors.text import TextExtractor, TextExtractorConfig
from libai.sinks.memory import MemorySink, MemorySinkConfig
from libai.state.memory import MemoryStateStore, MemoryStateStoreConfig
from libai.state.sqlite import SqliteStateStore, SqliteStateStoreConfig
from libai.testing import (
    ChunkerContract,
    ConnectorContract,
    EmbedderContract,
    ExtractorContract,
    SinkContract,
    StateStoreContract,
)


class TestMemoryStateStore(StateStoreContract):
    @pytest.fixture
    def state_store(self) -> StateStore:
        return MemoryStateStore(MemoryStateStoreConfig())


class TestSqliteStateStore(StateStoreContract):
    @pytest.fixture
    def state_store(self, tmp_path: Path) -> StateStore:
        return SqliteStateStore(SqliteStateStoreConfig(path=tmp_path / "state.db"))


class TestMemorySink(SinkContract):
    @pytest.fixture
    def sink(self) -> Sink:
        return MemorySink(MemorySinkConfig())


class TestMemorySinkWithSnapshot(SinkContract):
    @pytest.fixture
    def sink(self, tmp_path: Path) -> Sink:
        return MemorySink(MemorySinkConfig(path=tmp_path / "index.json"))


class TestFixedSizeChunker(ChunkerContract):
    @pytest.fixture
    def chunker(self) -> Chunker:
        return FixedSizeChunker(FixedSizeChunkerConfig(size=40, overlap=10))

    @pytest.fixture
    def max_chunk_size(self) -> int:
        return 40


class TestFakeEmbedder(EmbedderContract):
    @pytest.fixture
    def embedder(self) -> Embedder:
        return FakeEmbedder(FakeEmbedderConfig(dimensions=64))


class TestTextExtractor(ExtractorContract):
    @pytest.fixture
    def extractor(self) -> Extractor:
        return TextExtractor(TextExtractorConfig())

    @pytest.fixture
    def payload(self) -> bytes:
        return "Boro rice harvest — up 12% in Sylhet.\nSecond line.\n".encode()


class TestPdfExtractor(ExtractorContract):
    @pytest.fixture
    def extractor(self) -> Extractor:
        return PdfExtractor(PdfExtractorConfig())

    @pytest.fixture
    def payload(self) -> bytes:
        return make_pdf("Roads were rebuilt in 2019.", "", "Enrolment rose by a third.")


class TestPyMuPdfExtractor(ExtractorContract):
    @pytest.fixture
    def extractor(self) -> Extractor:
        pytest.importorskip("pymupdf", reason="needs the optional extra libai[pymupdf]")
        return PyMuPdfExtractor(PyMuPdfExtractorConfig())

    @pytest.fixture
    def payload(self) -> bytes:
        return make_pdf("Roads were rebuilt in 2019.", "", "Enrolment rose by a third.")


class TestExtractorRouter(ExtractorContract):
    @pytest.fixture
    def extractor(self) -> Extractor:
        return ExtractorRouter(
            {
                "text/plain": TextExtractor(TextExtractorConfig()),
                "application/pdf": PdfExtractor(PdfExtractorConfig()),
            }
        )

    @pytest.fixture
    def record(self) -> Record:
        return self.sample_record().model_copy(update={"mime_type": "application/pdf"})

    @pytest.fixture
    def payload(self) -> bytes:
        return make_pdf("Roads were rebuilt in 2019.", "Enrolment rose by a third.")


class TestFileConnector(ConnectorContract):
    @pytest.fixture
    def connector(self, tmp_path: Path) -> Connector:
        (tmp_path / "nested").mkdir()
        (tmp_path / "a.txt").write_text("first file", encoding="utf-8")
        (tmp_path / "nested" / "b.txt").write_text("second file", encoding="utf-8")
        return FileConnector(FileConnectorConfig(path=tmp_path))
