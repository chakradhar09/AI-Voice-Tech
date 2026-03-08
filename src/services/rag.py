from __future__ import annotations

from pathlib import Path

import chromadb
from langchain.text_splitter import RecursiveCharacterTextSplitter
from google import genai


class RAGService:
    def __init__(
        self,
        api_key: str,
        persist_dir: str,
        embedding_model: str = "models/gemini-embedding-001",
        collection_name: str = "knowledge",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        top_k: int = 3,
    ) -> None:
        self._genai_client = genai.Client(api_key=api_key)
        self._embedding_model = embedding_model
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

        files = list(knowledge_path.glob("**/*.txt")) + list(knowledge_path.glob("**/*.md"))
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
            text = file_path.read_text(encoding="utf-8")
            if not text.strip():
                continue
            chunks = splitter.split_text(text)
            for chunk in chunks:
                all_chunks.append(chunk)
                all_metadatas.append({"source": file_path.name})

        if not all_chunks:
            return 0

        # Skip if already indexed the same count
        if self._collection.count() >= len(all_chunks):
            return self._collection.count()

        embeddings = self._embed_texts(all_chunks)
        ids = [f"chunk_{i}" for i in range(len(all_chunks))]

        self._collection.upsert(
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

        query_embedding = self._embed_texts([text])[0]
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(self._top_k, self._collection.count()),
        )

        documents = results.get("documents", [[]])[0]
        if not documents:
            return ""

        return "\n\n---\n\n".join(documents)

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        result = self._genai_client.models.embed_content(
            model=self._embedding_model,
            contents=texts,
        )
        return [e.values for e in result.embeddings]
