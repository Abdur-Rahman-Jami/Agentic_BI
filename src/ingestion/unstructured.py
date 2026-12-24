"""Unstructured document ingestion (PDF via Docling -> CPU embeddings -> Qdrant local disk)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from src.config import settings


def parse_pdf_to_markdown(file_path: str | Path) -> str:
    """Parse a PDF into clean Markdown (preserving financial tables) using Docling."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    result = converter.convert(str(path))
    return result.document.export_to_markdown()


def chunk_markdown(
    text: str,
    source_name: str,
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[dict[str, Any]]:
    """Split Markdown text into overlapping chunks with source metadata."""
    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: list[dict[str, Any]] = []
    start = 0
    idx = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Prefer breaking on a paragraph or newline boundary
            nl = cleaned.rfind("\n", start + chunk_size // 2, end)
            if nl != -1:
                end = nl + 1

        chunk_text = cleaned[start:end].strip()
        if chunk_text:
            chunks.append(
                {
                    "chunk_id": idx,
                    "source": source_name,
                    "text": chunk_text,
                }
            )
            idx += 1

        if end >= length:
            break
        start = max(end - overlap, start + 1)

    return chunks


class LocalVectorStore:
    """Qdrant local-disk vector store paired with CPU-pinned bge-small embeddings."""

    def __init__(
        self,
        qdrant_path: str | Path | None = None,
        collection_name: str | None = None,
        embedding_model: str | None = None,
        device: str | None = None,
    ) -> None:
        self.qdrant_path = Path(qdrant_path) if qdrant_path else settings.qdrant_path
        self.qdrant_path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or settings.qdrant_collection
        self.embedding_model_name = embedding_model or settings.embedding_model
        self.device = device or settings.embedding_device
        self._embedder: SentenceTransformer | None = None
        self._client: QdrantClient | None = None

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embedding_model_name, device=self.device)
        return self._embedder

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            self._client = QdrantClient(path=str(self.qdrant_path))
            self._ensure_collection()
        return self._client

    def _ensure_collection(self) -> None:
        assert self._client is not None
        existing = {c.name for c in self._client.get_collections().collections}
        if self.collection_name not in existing:
            dim = self.embedder.get_embedding_dimension()
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def index_pdf(self, file_path: str | Path) -> dict[str, Any]:
        """Parse a PDF with Docling, embed chunks on CPU, and store in Qdrant."""
        path = Path(file_path)
        markdown = parse_pdf_to_markdown(path)
        chunks = chunk_markdown(markdown, source_name=path.name)
        if not chunks:
            return {"source": path.name, "chunks_indexed": 0}

        vectors = self.embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{path.name}:{c['chunk_id']}")),
                vector=vec.tolist(),
                payload=c,
            )
            for c, vec in zip(chunks, vectors)
        ]
        # Remove prior chunks for the same filename so re-uploads never leave stale trailing chunks
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(must=[FieldCondition(key="source", match=MatchValue(value=path.name))]),
        )
        self.client.upsert(collection_name=self.collection_name, points=points)
        return {"source": path.name, "chunks_indexed": len(points)}

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Retrieve top-k semantically relevant document chunks."""
        if not query.strip():
            return []
        query_vec = self.embedder.encode([query], normalize_embeddings=True)[0].tolist()
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            limit=top_k,
        )
        results: list[dict[str, Any]] = []
        for hit in response.points:
            payload = hit.payload or {}
            results.append(
                {
                    "score": round(float(hit.score), 4),
                    "source": payload.get("source", "unknown"),
                    "chunk_id": payload.get("chunk_id", -1),
                    "text": payload.get("text", ""),
                }
            )
        return results

    def list_sources(self) -> list[str]:
        """Return distinct document source filenames indexed in Qdrant."""
        points, _ = self.client.scroll(collection_name=self.collection_name, limit=500, with_payload=True)
        sources = sorted({p.payload.get("source", "") for p in points if p.payload and p.payload.get("source")})
        return sources

    def clear(self) -> None:
        """Delete and recreate the collection."""
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name in existing:
            self.client.delete_collection(self.collection_name)
        self._ensure_collection()

    def close(self) -> None:
        """Release the Qdrant local-disk file lock."""
        if self._client is not None:
            self._client.close()
            self._client = None
