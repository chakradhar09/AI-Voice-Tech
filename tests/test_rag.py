import os
import shutil
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from src.services.rag import RAGService


@pytest.fixture
def temp_dirs():
    knowledge_dir = tempfile.mkdtemp()
    persist_dir = tempfile.mkdtemp()
    yield knowledge_dir, persist_dir
    shutil.rmtree(knowledge_dir, ignore_errors=True)
    shutil.rmtree(persist_dir, ignore_errors=True)


class TestRAGService:
    @patch("src.services.rag.make_client")
    def test_load_empty_dir(self, mock_client_cls: MagicMock, temp_dirs: tuple[str, str]) -> None:
        knowledge_dir, persist_dir = temp_dirs
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        rag = RAGService(api_key="test-key", persist_dir=persist_dir)
        count = rag.load_documents(knowledge_dir)
        assert count == 0

    @patch("src.services.rag.make_client")
    def test_load_nonexistent_dir(self, mock_client_cls: MagicMock, temp_dirs: tuple[str, str]) -> None:
        _, persist_dir = temp_dirs
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        rag = RAGService(api_key="test-key", persist_dir=persist_dir)
        count = rag.load_documents("/nonexistent/path")
        assert count == 0

    @patch("src.services.rag.make_client")
    def test_load_documents_indexes_chunks(self, mock_client_cls: MagicMock, temp_dirs: tuple[str, str]) -> None:
        knowledge_dir, persist_dir = temp_dirs
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        # Write a sample file
        with open(os.path.join(knowledge_dir, "test.txt"), "w") as f:
            f.write("This is a test document with enough content to be chunked.\n" * 5)

        # Mock embeddings - return one embedding per input text
        def _fake_post(path: str, json: dict) -> MagicMock:
            response = MagicMock()
            response.json.return_value = {"data": [
                {"index": i, "embedding": [0.1, 0.2, 0.3]} for i, _ in enumerate(json["input"])
            ]}
            return response

        mock_client.post.side_effect = _fake_post

        rag = RAGService(api_key="test-key", persist_dir=persist_dir, chunk_size=100)
        count = rag.load_documents(knowledge_dir)
        assert count >= 1
        assert rag.document_count >= 1

    @patch("src.services.rag.make_client")
    def test_query_empty_collection(self, mock_client_cls: MagicMock, temp_dirs: tuple[str, str]) -> None:
        _, persist_dir = temp_dirs
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        rag = RAGService(api_key="test-key", persist_dir=persist_dir)
        result = rag.query("test question")
        assert result == ""

    @patch("src.services.rag.make_client")
    def test_document_count_empty(self, mock_client_cls: MagicMock, temp_dirs: tuple[str, str]) -> None:
        _, persist_dir = temp_dirs
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        rag = RAGService(api_key="test-key", persist_dir=persist_dir)
        assert rag.document_count == 0

    @patch("src.services.rag.make_client")
    def test_load_md_files(self, mock_client_cls: MagicMock, temp_dirs: tuple[str, str]) -> None:
        knowledge_dir, persist_dir = temp_dirs
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        with open(os.path.join(knowledge_dir, "readme.md"), "w") as f:
            f.write("# Title\nSome markdown content here for indexing.\n" * 3)

        def _fake_post(path: str, json: dict) -> MagicMock:
            response = MagicMock()
            response.json.return_value = {"data": [
                {"index": i, "embedding": [0.1, 0.2, 0.3]} for i, _ in enumerate(json["input"])
            ]}
            return response

        mock_client.post.side_effect = _fake_post

        rag = RAGService(api_key="test-key", persist_dir=persist_dir, chunk_size=50)
        count = rag.load_documents(knowledge_dir)
        assert count >= 1

    @patch("src.services.rag.make_client")
    def test_skip_empty_files(self, mock_client_cls: MagicMock, temp_dirs: tuple[str, str]) -> None:
        knowledge_dir, persist_dir = temp_dirs
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        with open(os.path.join(knowledge_dir, "empty.txt"), "w") as f:
            f.write("")

        rag = RAGService(api_key="test-key", persist_dir=persist_dir)
        count = rag.load_documents(knowledge_dir)
        assert count == 0

    @patch("src.services.rag.make_client")
    def test_documents_and_queries_use_embeddinggemma_prefixes(
        self, mock_client_cls: MagicMock, temp_dirs: tuple[str, str]
    ) -> None:
        knowledge_dir, persist_dir = temp_dirs
        mock_client = mock_client_cls.return_value
        sent: list[list[str]] = []

        def _fake_post(path: str, json: dict) -> MagicMock:
            assert path == "/v2/embeddings" and json["model"] == "embeddinggemma-2"
            sent.append(json["input"])
            response = MagicMock()
            # Out of order on purpose: the service must sort by index.
            response.json.return_value = {"data": [
                {"index": i, "embedding": [1.0, float(i), 0.0]} for i in reversed(range(len(json["input"])))
            ]}
            return response

        mock_client.post.side_effect = _fake_post
        with open(os.path.join(knowledge_dir, "faq.txt"), "w") as f:
            f.write("Bulbul speaks Telugu.")

        rag = RAGService(api_key="test-key", persist_dir=persist_dir)
        rag.load_documents(knowledge_dir)
        assert rag.query("Which languages?") == "Bulbul speaks Telugu."

        assert sent[0] == ["title: none | text: Bulbul speaks Telugu."]
        assert sent[1] == ["task: search result | query: Which languages?"]
        assert rag._collection.name == "knowledge-embeddinggemma-2"

    @patch("src.services.rag.make_client")
    def test_reindexes_only_when_content_changes(
        self, mock_client_cls: MagicMock, temp_dirs: tuple[str, str]
    ) -> None:
        knowledge_dir, persist_dir = temp_dirs

        def _fake_post(path: str, json: dict) -> MagicMock:
            response = MagicMock()
            response.json.return_value = {"data": [
                {"index": i, "embedding": [1.0, 0.0, 0.0]} for i in range(len(json["input"]))
            ]}
            return response

        post = mock_client_cls.return_value.post
        post.side_effect = _fake_post
        path = os.path.join(knowledge_dir, "faq.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("First fact.\n\nSecond fact.\n\nThird fact.")
        # A file that is not valid UTF-8 must not stop loading.
        with open(os.path.join(knowledge_dir, "bad.txt"), "wb") as f:
            f.write(b"caf\xe9 menu")

        rag = RAGService(api_key="test-key", persist_dir=persist_dir, chunk_size=15, chunk_overlap=0)
        first = rag.load_documents(knowledge_dir)
        assert first == rag.document_count >= 4
        calls = post.call_count

        # Unchanged content (even after a restart): no re-embedding.
        rag = RAGService(api_key="test-key", persist_dir=persist_dir, chunk_size=15, chunk_overlap=0)
        assert rag.load_documents(knowledge_dir) == first
        assert post.call_count == calls

        # Shrunk content: re-embedded, and no stale chunks survive.
        with open(path, "w", encoding="utf-8") as f:
            f.write("New fact.")
        count = rag.load_documents(knowledge_dir)
        assert post.call_count == calls + 1
        assert rag.document_count == count < first
        docs = rag._collection.get()["documents"]
        assert "New fact." in docs and not any("Third" in d for d in docs)
