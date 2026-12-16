"""Every built-in implementation runs the contract suite of the Protocol it implements."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from pdfs import make_pdf

from libai.chunkers.fixed import FixedSizeChunker, FixedSizeChunkerConfig
from libai.chunkers.page_aware import PageAwareChunker, PageAwareChunkerConfig
from libai.chunkers.recursive import RecursiveTokenChunker, RecursiveTokenChunkerConfig
from libai.chunkers.router import ChunkerRouter
from libai.chunkers.whole import WholeRecordChunker, WholeRecordChunkerConfig
from libai.connectors.files import FileConnector, FileConnectorConfig
from libai.core import (
    Chunker,
    Connector,
    Embedder,
    Extractor,
    Record,
    Reranker,
    Sink,
    StateStore,
)
from libai.embedders.batching import BatchingEmbedder
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.embedders.sentence_transformers import (
    SentenceTransformerEmbedder,
    SentenceTransformerEmbedderConfig,
)
from libai.extractors.fallback import FallbackExtractor
from libai.extractors.pdf import PdfExtractor, PdfExtractorConfig
from libai.extractors.pymupdf import PyMuPdfExtractor, PyMuPdfExtractorConfig
from libai.extractors.router import ExtractorRouter
from libai.extractors.text import TextExtractor, TextExtractorConfig
from libai.extractors.txturl import TxtUrlExtractor, TxtUrlExtractorConfig
from libai.rerankers.cross_encoder import CrossEncoderReranker, CrossEncoderRerankerConfig
from libai.rerankers.fake import FakeReranker, FakeRerankerConfig
from libai.sinks.memory import MemorySink, MemorySinkConfig
from libai.state.memory import MemoryStateStore, MemoryStateStoreConfig
from libai.state.sqlite import SqliteStateStore, SqliteStateStoreConfig
from libai.testing import (
    ChunkerContract,
    ConnectorContract,
    EmbedderContract,
    ExtractorContract,
    KeywordSearchableContract,
    RerankerContract,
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


class TestMemorySink(SinkContract, KeywordSearchableContract):
    @pytest.fixture
    def sink(self) -> Sink:
        return MemorySink(MemorySinkConfig())


class TestMemorySinkWithSnapshot(SinkContract, KeywordSearchableContract):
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


#: The tokenizer the token chunkers' contract tests count with: one token per word.
WORDS = FakeEmbedder(FakeEmbedderConfig())


class TokenChunkerContract(ChunkerContract):
    """Measures Chunks in the tokens the chunker under test counts."""

    size_unit = "tokens"

    def chunk_size(self, text: str) -> int:
        return WORDS.count_tokens(text)


class TestRecursiveTokenChunker(TokenChunkerContract):
    @pytest.fixture
    def chunker(self) -> Chunker:
        return RecursiveTokenChunker(RecursiveTokenChunkerConfig(max_tokens=8, overlap=3), WORDS)

    @pytest.fixture
    def max_chunk_size(self) -> int:
        return 8


class TestPageAwareChunker(TokenChunkerContract):
    @pytest.fixture
    def chunker(self) -> Chunker:
        return PageAwareChunker(PageAwareChunkerConfig(max_tokens=8, overlap=3), WORDS)

    @pytest.fixture
    def max_chunk_size(self) -> int:
        return 8


class TestPageAwareChunkerSpanningPages(TokenChunkerContract):
    """Large enough that the sample's first page and the start of the second share a Chunk."""

    @pytest.fixture
    def chunker(self) -> Chunker:
        return PageAwareChunker(PageAwareChunkerConfig(max_tokens=40), WORDS)

    @pytest.fixture
    def max_chunk_size(self) -> int:
        return 40


class TestWholeRecordChunker(TokenChunkerContract):
    @pytest.fixture
    def chunker(self) -> Chunker:
        return WholeRecordChunker(WholeRecordChunkerConfig(max_tokens=40), WORDS)

    @pytest.fixture
    def max_chunk_size(self) -> int:
        return 40


class TestChunkerRouter(TokenChunkerContract):
    @pytest.fixture
    def chunker(self) -> Chunker:
        return ChunkerRouter(
            {"application/pdf": WholeRecordChunker(WholeRecordChunkerConfig(max_tokens=40), WORDS)},
            default=RecursiveTokenChunker(RecursiveTokenChunkerConfig(max_tokens=8), WORDS),
        )

    @pytest.fixture
    def record(self) -> Record:
        return self.sample_record().model_copy(update={"mime_type": "application/pdf"})

    @pytest.fixture
    def max_chunk_size(self) -> int:
        return 40


class TestFakeEmbedder(EmbedderContract):
    @pytest.fixture
    def embedder(self) -> Embedder:
        return FakeEmbedder(FakeEmbedderConfig(dimensions=64))


class TestBatchingEmbedder(EmbedderContract):
    @pytest.fixture
    def embedder(self) -> Embedder:
        return BatchingEmbedder(FakeEmbedder(FakeEmbedderConfig(dimensions=64)))


@pytest.mark.model
class TestSentenceTransformerEmbedder(EmbedderContract):
    @pytest.fixture
    def embedder(self) -> Embedder:
        pytest.importorskip(
            "sentence_transformers", reason="needs the optional extra libai[sentence-transformers]"
        )
        return SentenceTransformerEmbedder(SentenceTransformerEmbedderConfig(batch_size=2))


class TestFakeReranker(RerankerContract):
    @pytest.fixture
    def reranker(self) -> Reranker:
        return FakeReranker(FakeRerankerConfig())


@pytest.mark.model
class TestCrossEncoderReranker(RerankerContract):
    @pytest.fixture
    def reranker(self) -> Reranker:
        pytest.importorskip(
            "sentence_transformers", reason="needs the optional extra libai[sentence-transformers]"
        )
        return CrossEncoderReranker(CrossEncoderRerankerConfig(batch_size=2))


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


TXT_URL = "https://documents1.worldbank.org/curated/en/1/text/Roads.txt"


def txturl_extractor() -> TxtUrlExtractor:
    def serve(request: httpx.Request) -> httpx.Response:
        if str(request.url) != TXT_URL:
            return httpx.Response(404)
        return httpx.Response(200, text="Roads were rebuilt in 2019.\r\nEnrolment rose.\n")

    return TxtUrlExtractor(
        TxtUrlExtractorConfig(min_interval=0), transport=httpx.MockTransport(serve)
    )


def with_txt_url(record: Record) -> Record:
    return record.model_copy(update={"metadata": {"txt_url": TXT_URL}})


class TestTxtUrlExtractor(ExtractorContract):
    @pytest.fixture
    def extractor(self) -> Extractor:
        return txturl_extractor()

    @pytest.fixture
    def record(self) -> Record:
        return with_txt_url(self.sample_record())

    @pytest.fixture
    def payload(self) -> bytes:
        return b"%PDF- the payload is not read"


class TestFallbackExtractor(ExtractorContract):
    """A scanned PDF (pages with no text) falls back to the text file."""

    @pytest.fixture
    def extractor(self) -> Extractor:
        return FallbackExtractor(PdfExtractor(PdfExtractorConfig()), txturl_extractor())

    @pytest.fixture
    def record(self) -> Record:
        return with_txt_url(self.sample_record()).model_copy(
            update={"mime_type": "application/pdf"}
        )

    @pytest.fixture
    def payload(self) -> bytes:
        return make_pdf("", "")


class TestFileConnector(ConnectorContract):
    @pytest.fixture
    def connector(self, tmp_path: Path) -> Connector:
        (tmp_path / "nested").mkdir()
        (tmp_path / "a.txt").write_text("first file", encoding="utf-8")
        (tmp_path / "nested" / "b.txt").write_text("second file", encoding="utf-8")
        return FileConnector(FileConnectorConfig(path=tmp_path))
