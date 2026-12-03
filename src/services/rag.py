from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.services.sarvam import make_client, post

logger = logging.getLogger(__name__)

# EmbeddingGemma task prefixes (Sarvam docs): queries and passages embed differently.
QUERY_PREFIX = "task: search result | query: "
DOCUMENT_PREFIX = "title: none | text: "
MAX_FILE_BYTES = 1_000_000  # bigger files are skipped: almost certainly not hand-written knowledge
EMBED_BATCH = 64            # texts per embeddings request, so a large folder isn't one huge call


class RAGService:
    def __init__(
        self,
        api_key: str,
        persist_dir: str,
        embedding_model: str = "embeddinggemma-2",
        collection_name: str | None = None,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        top_k: int = 3,
    ) -> None:
        self._client = make_client(api_key)
        self._embedding_model = embedding_model
        # One collection per embedding model: vectors from different models can't be mixed.
        collection_name = collection_name or f"knowledge-{embedding_model}"
        self._top_k = top_k
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

        self._chroma_client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._count = self._collection.count()  # cached: only load_documents changes it

    @property
    def document_count(self) -> int:
        return self._count

    @staticmethod
    def _knowledge_files(knowledge_path: Path) -> list[Path]:
        files = []
        for path in sorted(knowledge_path.glob("**/*.txt")) + sorted(knowledge_path.glob("**/*.md")):
            if path.is_symlink() or not path.is_file():
                continue  # a link could point anywhere on the machine
            if path.stat().st_size > MAX_FILE_BYTES:
                logger.warning("Skipping %s: larger than %d bytes", path.name, MAX_FILE_BYTES)
                continue
            files.append(path)
        return files

    def load_documents(self, knowledge_dir: str) -> int:
        """Load all .txt and .md files from the knowledge directory. Returns count of chunks added."""
        knowledge_path = Path(knowledge_dir)
        if not knowledge_path.exists():
            return 0

        files = self._knowledge_files(knowledge_path)
        if not files:
            return 0

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        all_chunks: list[str] = []
        all_metadatas: list[dict[str, str]] = []

        for file_path in files:
            # errors="replace": one badly encoded file must not stop startup.
            text = file_path.read_text(encoding="utf-8", errors="replace")
            if not text.strip():
                continue
            for chunk in splitter.split_text(text):
                all_chunks.append(chunk)
                all_metadatas.append({"source": file_path.name})

        if not all_chunks:
            return 0

        # Re-index only when the chunks or the model changed. Replace the whole collection
        # so edited or shrunk knowledge leaves no stale chunks behind.
        digest = hashlib.sha256(self._embedding_model.encode())
        for chunk, meta in zip(all_chunks, all_metadatas):
            digest.update(f"\0{meta['source']}\0{chunk}".encode())
        content_hash = digest.hexdigest()
        if (self._collection.metadata or {}).get("content_hash") == content_hash and self._count:
            return len(all_chunks)

        # Embed first so a failed API call keeps the old index.
        embeddings = self._embed_texts([DOCUMENT_PREFIX + chunk for chunk in all_chunks])
        ids = [f"chunk_{i}" for i in range(len(all_chunks))]

        # Build the new index beside the old one and swap only when it's complete, so a failure
        # here leaves the old index answering questions.
        name = self._collection.name
        staging = f"{name}-next"
        self._drop(staging)  # left over from a crash mid-swap
        fresh = self._chroma_client.create_collection(name=staging, metadata={"hnsw:space": "cosine"})
        fresh.add(ids=ids, embeddings=embeddings, documents=all_chunks, metadatas=all_metadatas)
        self._chroma_client.delete_collection(name)
        # The hash goes on last, with the rename: a crash before it means the next start re-indexes.
        # (Chroma keeps the cosine setting in the collection config, so it survives this.)
        fresh.modify(name=name, metadata={"content_hash": content_hash})
        self._collection, self._count = fresh, len(all_chunks)
        return self._count

    def _drop(self, name: str) -> None:
        try:
            self._chroma_client.delete_collection(name)
        except ValueError:
            pass  # not there

    def query(self, text: str) -> str:
        """Query the knowledge base and return combined context string."""
        if self._count == 0:
            return ""

        query_embedding = self._embed_texts([QUERY_PREFIX + text])[0]
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(self._top_k, self._count),
        )

        documents = results.get("documents", [[]])[0]
        if not documents:
            return ""

        return "\n\n---\n\n".join(documents)

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            response = post(
                self._client,
                "/v2/embeddings",
                json={"model": self._embedding_model, "input": texts[start : start + EMBED_BATCH], "encoding_format": "float"},
            )
            data = sorted(response.json()["data"], key=lambda item: item["index"])
            embeddings += [item["embedding"] for item in data]
        return embeddings
