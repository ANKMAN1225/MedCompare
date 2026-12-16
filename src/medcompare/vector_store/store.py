from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb

logger = logging.getLogger(__name__)


class LocalVectorStore:
    """Persistent ChromaDB vector store with cosine search and metadata filtering.

    It retains the former ``LocalVectorStore`` API so existing callers do not
    need to change. Callers supply precomputed embeddings, so Chroma does not
    download or execute an embedding model.
    """

    COLLECTION_NAME = "drug_label_chunks"

    def __init__(self, persist_dir: Path | str):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
        legacy_file = self.persist_dir / "vector_index.json"
        if self.collection.count() == 0 and legacy_file.exists():
            logger.warning(
                "Legacy JSON index found at %s. Rebuild it with "
                "scripts/build_vector_index.py to populate ChromaDB.",
                legacy_file,
            )

    @property
    def ids(self) -> List[str]:
        """Stored IDs, retained for compatibility with the JSON implementation."""
        return self.collection.get(include=[])["ids"]

    @property
    def texts(self) -> List[str]:
        """Stored documents, retained for compatibility with the JSON implementation."""
        return self.collection.get(include=["documents"])["documents"]

    @property
    def metadatas(self) -> List[Dict[str, Any]]:
        """Stored metadata, retained for compatibility with the JSON implementation."""
        return self.collection.get(include=["metadatas"])["metadatas"]

    def count(self) -> int:
        return self.collection.count()

    def add_documents(
        self,
        ids: List[str],
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]] | None = None,
    ) -> None:
        """Add documents with IDs, text content, embeddings, and metadata."""
        if len(ids) != len(texts) or len(ids) != len(embeddings):
            raise ValueError("ids, texts, and embeddings must have the same length.")

        if metadatas is not None and len(metadatas) != len(ids):
            raise ValueError("metadatas must have the same length as ids.")
        if not ids:
            return

        cleaned_metadatas = [
            self._clean_metadata(meta) or None for meta in (metadatas or [{} for _ in ids])
        ]
        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=cleaned_metadatas,
        )
        logger.info("Upserted %s documents into ChromaDB at %s", len(ids), self.persist_dir)

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Search for top_k nearest documents matching query embedding and optional metadata filter."""
        if top_k <= 0 or self.count() == 0:
            return []

        filters = self._clean_metadata(filter_metadata) if filter_metadata else {}
        # Chroma accepts a single field predicate directly, but multiple
        # predicates must be grouped under a logical operator.
        if len(filters) <= 1:
            where = filters or None
        else:
            where = {"$and": [{key: value} for key, value in filters.items()]}
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.count()),
            where=where or None,
            include=["documents", "metadatas", "distances"],
        )
        return [
            {
                "id": doc_id,
                "text": document,
                "metadata": metadata or {},
                # Chroma cosine distance is 1 - cosine similarity.
                "score": float(1 - distance),
            }
            for doc_id, document, metadata, distance in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        ]

    def save(self) -> None:
        """Retained for API compatibility; ChromaDB persists writes immediately."""
        logger.info("ChromaDB writes are persisted automatically at %s", self.persist_dir)

    def close(self) -> None:
        """Release ChromaDB resources, including Windows file handles."""
        self.client.close()

    def __enter__(self) -> "LocalVectorStore":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    @staticmethod
    def _clean_metadata(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Remove null fields, which ChromaDB does not accept as metadata values."""
        return {key: value for key, value in (metadata or {}).items() if value is not None}
