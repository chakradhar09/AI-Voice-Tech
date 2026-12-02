from __future__ import annotations

import hashlib
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.services.sarvam import make_client

# EmbeddingGemma task prefixes (Sarvam docs): queries and passages embed differently.
QUERY_PREFIX = "task: search result | query: "
DOCUMENT_PREFIX = "title: none | text: "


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

    @property
    def document_count(self) -> int:
        return self._collection.count()

    def load_documents(self, knowledge_dir: str) -> int:
        """Load all .txt and .md files from the knowledge directory. Returns count of chunks added."""
        knowledge_path = Path(knowledge_dir)
        if not knowledge_path.exists():
            return 0

        files = sorted(knowledge_path.glob("**/*.txt")) + sorted(knowledge_path.glob("**/*.md"))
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
            chunks = splitter.split_text(text)
            for chunk in chunks:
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
        if (self._collection.metadata or {}).get("content_hash") == content_hash:
            return len(all_chunks)

        # Embed first so a failed API call keeps the old index.
        embeddings = self._embed_texts([DOCUMENT_PREFIX + chunk for chunk in all_chunks])
        ids = [f"chunk_{i}" for i in range(len(all_chunks))]

        name = self._collection.name
        self._chroma_client.delete_collection(name)
        self._collection = self._chroma_client.create_collection(
            name=name,
            metadata={"hnsw:space": "cosine", "content_hash": content_hash},
        )
        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=all_chunks,
            metadatas=all_metadatas,
        )
        return len(all_chunks)

    def query(self, text: str) -> str:
        """Query the knowledge base and return combined context string."""
        if self._collection.count() == 0:
            return ""

        query_embedding = self._embed_texts([QUERY_PREFIX + text])[0]
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(self._top_k, self._collection.count()),
        )

        documents = results.get("documents", [[]])[0]
        if not documents:
            return ""

        return "\n\n---\n\n".join(documents)

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        response = self._client.post(
            "/v2/embeddings",
            json={"model": self._embedding_model, "input": texts, "encoding_format": "float"},
        )
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in data]
