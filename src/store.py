from __future__ import annotations

from typing import Any, Callable

from .chunking import _dot
from .embeddings import _mock_embed
from .models import Document


class EmbeddingStore:
    """
    A vector store for text chunks.

    Tries to use ChromaDB if available; falls back to an in-memory store.
    The embedding_fn parameter allows injection of mock embeddings for tests.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        self._collection_name = collection_name
        self._use_chroma = False
        self._store: list[dict[str, Any]] = []
        self._collection = None
        self._next_index = 0

        try:
            import chromadb
            from chromadb.config import Settings
            
            # Using EphemeralClient or Client with allow_reset=True
            self._client = chromadb.Client(Settings(allow_reset=True))
            try:
                self._client.delete_collection(name=collection_name)
            except Exception:
                pass
                
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            self._use_chroma = True
        except Exception:
            self._use_chroma = False
            self._collection = None

    def _make_record(self, doc: Document) -> dict[str, Any]:
        """build a normalized stored record for one document"""
        return {
            "id": doc.id,
            "content": doc.content,
            "metadata": doc.metadata,
            "embedding": self._embedding_fn(doc.content)
        }

    def _search_records(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        """run in-memory similarity search over provided records"""
        query_embedding = self._embedding_fn(query)
        
        results = []
        for rec in records:
            # We need compute_similarity but it's in chunking.py. 
            # store.py imports _dot from chunking. Let's use that or the full formula.
            # Actually, compute_similarity is what we want.
            from .chunking import compute_similarity
            score = compute_similarity(query_embedding, rec["embedding"])
            results.append({
                "id": rec["id"],
                "content": rec["content"],
                "metadata": rec["metadata"],
                "score": score
            })
        
        # Sort by score descending
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def add_documents(self, docs: list[Document]) -> None:
        """
        Embed each document's content and store it.
        """
        if self._use_chroma:
            ids = [f"{doc.id}_{self._next_index + i}" for i, doc in enumerate(docs)]
            contents = [doc.content for doc in docs]
            # ChromaDB v0.4+ requires non-empty metadata dicts if provided
            metadatas = []
            for doc in docs:
                m = doc.metadata.copy() if doc.metadata else {}
                m["doc_id"] = doc.id # Ensure we can delete by doc_id later
                metadatas.append(m)
                
            embeddings = [self._embedding_fn(doc.content) for doc in docs]
            self._collection.add(
                ids=ids,
                documents=contents,
                metadatas=metadatas,
                embeddings=embeddings
            )
        
        # Always add to in-memory for consistency/fallback
        for doc in docs:
            rec = self._make_record(doc)
            rec["internal_id"] = f"{doc.id}_{self._next_index}"
            self._store.append(rec)
            self._next_index += 1

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Find the top_k most similar documents to query.
        """
        if self._use_chroma:
            query_embedding = self._embedding_fn(query)
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )
            # Format results
            formatted = []
            for i in range(len(results["ids"][0])):
                formatted.append({
                    "id": results["ids"][0][i],
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": 1.0 - results["distances"][0][i] if results["distances"] else 0.0
                })
            return formatted
        else:
            return self._search_records(query, self._store, top_k)

    def get_collection_size(self) -> int:
        """Return the total number of stored chunks."""
        if self._use_chroma:
            return self._collection.count()
        return len(self._store)

    def search_with_filter(self, query: str, top_k: int = 3, metadata_filter: dict = None) -> list[dict]:
        """
        Search with optional metadata pre-filtering.
        """
        if metadata_filter is None:
            return self.search(query, top_k)

        if self._use_chroma:
            query_embedding = self._embedding_fn(query)
            # ChromaDB filter syntax: {"key": "value"}
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=metadata_filter
            )
            formatted = []
            for i in range(len(results["ids"][0])):
                formatted.append({
                    "id": results["ids"][0][i],
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": 1.0 - results["distances"][0][i] if results["distances"] else 0.0
                })
            return formatted
        else:
            # Manual filtering
            filtered_records = []
            for rec in self._store:
                match = True
                for k, v in metadata_filter.items():
                    if rec["metadata"].get(k) != v:
                        match = False
                        break
                if match:
                    filtered_records.append(rec)
            return self._search_records(query, filtered_records, top_k)

    def delete_document(self, doc_id: str) -> bool:
        """
        Remove all chunks belonging to a document.
        """
        initial_size = self.get_collection_size()
        
        if self._use_chroma:
            # Assuming chunks have metadata['doc_id'] or we use the ID directly
            # The test says metadata['doc_id'] == doc_id or id == doc_id
            # Let's check both
            self._collection.delete(ids=[doc_id])
            # And by doc_id in metadata if it exists
            self._collection.delete(where={"doc_id": doc_id})
        
        # In-memory delete
        # Test expects True if ANY chunks were removed.
        new_store = []
        removed = False
        for rec in self._store:
            # Checking both ID and metadata['doc_id'] to be safe
            if rec["id"] == doc_id or rec["metadata"].get("doc_id") == doc_id:
                removed = True
            else:
                new_store.append(rec)
        
        self._store = new_store
        return removed or (self.get_collection_size() < initial_size if self._use_chroma else False)
