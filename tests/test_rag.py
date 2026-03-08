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
    @patch("src.services.rag.genai.Client")
    def test_load_empty_dir(self, mock_client_cls: MagicMock, temp_dirs: tuple[str, str]) -> None:
        knowledge_dir, persist_dir = temp_dirs
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        rag = RAGService(api_key="test-key", persist_dir=persist_dir)
        count = rag.load_documents(knowledge_dir)
        assert count == 0

    @patch("src.services.rag.genai.Client")
    def test_load_nonexistent_dir(self, mock_client_cls: MagicMock, temp_dirs: tuple[str, str]) -> None:
        _, persist_dir = temp_dirs
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        rag = RAGService(api_key="test-key", persist_dir=persist_dir)
        count = rag.load_documents("/nonexistent/path")
        assert count == 0

    @patch("src.services.rag.genai.Client")
    def test_load_documents_indexes_chunks(self, mock_client_cls: MagicMock, temp_dirs: tuple[str, str]) -> None:
        knowledge_dir, persist_dir = temp_dirs
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        # Write a sample file
        with open(os.path.join(knowledge_dir, "test.txt"), "w") as f:
            f.write("This is a test document with enough content to be chunked.\n" * 5)

        # Mock embeddings - return one embedding per input text
        def _fake_embed(model: str, contents: list[str]) -> MagicMock:
            result = MagicMock()
            embeddings = []
            for _ in contents:
                emb = MagicMock()
                emb.values = [0.1, 0.2, 0.3]
                embeddings.append(emb)
            result.embeddings = embeddings
            return result

        mock_client.models.embed_content.side_effect = _fake_embed

        rag = RAGService(api_key="test-key", persist_dir=persist_dir, chunk_size=100)
        count = rag.load_documents(knowledge_dir)
        assert count >= 1
        assert rag.document_count >= 1

    @patch("src.services.rag.genai.Client")
    def test_query_empty_collection(self, mock_client_cls: MagicMock, temp_dirs: tuple[str, str]) -> None:
        _, persist_dir = temp_dirs
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        rag = RAGService(api_key="test-key", persist_dir=persist_dir)
        result = rag.query("test question")
        assert result == ""

    @patch("src.services.rag.genai.Client")
    def test_document_count_empty(self, mock_client_cls: MagicMock, temp_dirs: tuple[str, str]) -> None:
        _, persist_dir = temp_dirs
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        rag = RAGService(api_key="test-key", persist_dir=persist_dir)
        assert rag.document_count == 0

    @patch("src.services.rag.genai.Client")
    def test_load_md_files(self, mock_client_cls: MagicMock, temp_dirs: tuple[str, str]) -> None:
        knowledge_dir, persist_dir = temp_dirs
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        with open(os.path.join(knowledge_dir, "readme.md"), "w") as f:
            f.write("# Title\nSome markdown content here for indexing.\n" * 3)

        def _fake_embed(model: str, contents: list[str]) -> MagicMock:
            result = MagicMock()
            embeddings = []
            for _ in contents:
                emb = MagicMock()
                emb.values = [0.1, 0.2, 0.3]
                embeddings.append(emb)
            result.embeddings = embeddings
            return result

        mock_client.models.embed_content.side_effect = _fake_embed

        rag = RAGService(api_key="test-key", persist_dir=persist_dir, chunk_size=50)
        count = rag.load_documents(knowledge_dir)
        assert count >= 1

    @patch("src.services.rag.genai.Client")
    def test_skip_empty_files(self, mock_client_cls: MagicMock, temp_dirs: tuple[str, str]) -> None:
        knowledge_dir, persist_dir = temp_dirs
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        with open(os.path.join(knowledge_dir, "empty.txt"), "w") as f:
            f.write("")

        rag = RAGService(api_key="test-key", persist_dir=persist_dir)
        count = rag.load_documents(knowledge_dir)
        assert count == 0
