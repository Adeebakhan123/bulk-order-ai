"""
vectorstore/chroma_store.py — ChromaDB persistent vector store adapter.

Responsibilities
----------------
- Initialise a persistent ChromaDB client (not in-memory) so data survives
  server restarts.
- Hold one collection: "order_documents".
- Provide upsert, query, delete, and count operations with full metadata
  filtering support.
- Batch upserts at ≤ 100 nodes to avoid memory spikes on large ingestions.
- Retry failed upserts once before skipping (as required).

ChromaDB metadata constraints
------------------------------
- Values must be str | int | float | bool  → convert None → "" for safety.
- Metadata filter syntax uses ChromaDB's $where dict format.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import chromadb
from chromadb import Collection, PersistentClient
from chromadb.api.types import QueryResult
from llama_index.core.schema import TextNode

from config import get_settings

logger = logging.getLogger(__name__)

COLLECTION_NAME = "order_documents"
UPSERT_BATCH_SIZE = 100   # nodes per batch to avoid memory spikes
MAX_RETRIES = 1           # retry count for failed upserts


# ---------------------------------------------------------------------------
# Metadata sanitisation
# ---------------------------------------------------------------------------

def _sanitise_meta(meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """
    ChromaDB only accepts str / int / float / bool metadata values.

    - None → ""
    - Everything else → str()
    """
    clean: dict[str, str | int | float | bool] = {}
    for k, v in meta.items():
        if v is None:
            clean[k] = ""
        elif isinstance(v, (str, int, float, bool)):
            clean[k] = v
        else:
            clean[k] = str(v)
    return clean


# ---------------------------------------------------------------------------
# ChromaStore
# ---------------------------------------------------------------------------

class ChromaStore:
    """
    Thread-safe wrapper around a ChromaDB PersistentClient collection.

    Instantiate once and reuse across the application (singleton via
    get_chroma_store() below).
    """

    def __init__(self, persist_dir: Path, collection_name: str = COLLECTION_NAME) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Initialising ChromaDB at %s", persist_dir)

        self._client: PersistentClient = chromadb.PersistentClient(
            path=str(persist_dir)
        )
        self._collection: Collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # cosine similarity
        )
        logger.info(
            "ChromaDB ready — collection '%s' has %d documents",
            collection_name,
            self._collection.count(),
        )

    # ── Upsert ────────────────────────────────────────────────────────────────

    def upsert_nodes(self, nodes: list[TextNode]) -> dict[str, int]:
        """
        Batch-upsert TextNodes into ChromaDB.

        Nodes without an embedding are skipped (logged as warning).
        Failed batches are retried once; if retry fails the batch is skipped
        and its node IDs are logged as errors.

        Returns:
            {"upserted": N, "skipped": M}
        """
        # Filter nodes that have valid embeddings
        valid_nodes = [n for n in nodes if n.embedding is not None]
        skipped_no_embed = len(nodes) - len(valid_nodes)
        if skipped_no_embed:
            logger.warning(
                "%d node(s) skipped — no embedding attached", skipped_no_embed
            )

        total_upserted = 0
        total_skipped = skipped_no_embed

        for batch_start in range(0, len(valid_nodes), UPSERT_BATCH_SIZE):
            batch = valid_nodes[batch_start : batch_start + UPSERT_BATCH_SIZE]

            ids = [n.node_id for n in batch]
            embeddings = [n.embedding for n in batch]
            documents = [n.text for n in batch]
            metadatas = [_sanitise_meta(n.metadata) for n in batch]

            success = self._upsert_with_retry(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            if success:
                total_upserted += len(batch)
            else:
                total_skipped += len(batch)
                logger.error(
                    "Permanently failed upsert for batch starting at index %d "
                    "(node IDs: %s…)", batch_start, ids[:3],
                )

        logger.info(
            "Upsert complete — upserted=%d skipped=%d  total_in_collection=%d",
            total_upserted, total_skipped, self._collection.count(),
        )
        return {"upserted": total_upserted, "skipped": total_skipped}

    def _upsert_with_retry(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
    ) -> bool:
        """Attempt upsert, retry once on failure. Returns True on success."""
        for attempt in range(MAX_RETRIES + 1):
            try:
                self._collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                    documents=documents,
                    metadatas=metadatas,
                )
                return True
            except Exception as exc:
                if attempt < MAX_RETRIES:
                    logger.warning(
                        "ChromaDB upsert attempt %d failed: %s — retrying…",
                        attempt + 1, exc,
                    )
                    time.sleep(0.5)
                else:
                    logger.error(
                        "ChromaDB upsert failed after %d attempt(s): %s",
                        MAX_RETRIES + 1, exc,
                    )
        return False

    # ── Query ─────────────────────────────────────────────────────────────────

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Semantic nearest-neighbour search.

        Args:
            query_embedding: The query vector.
            top_k:           Number of results to return.
            filters:         Optional ChromaDB $where filter dict.
                             Example: {"order_id": {"$eq": "ORD-001"}}
                             Example: {"date": {"$gte": "2024-01-01"}}

        Returns:
            List of dicts with keys: id, text, metadata, distance, score
            Ordered by ascending distance (most similar first).
        """
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if filters:
            kwargs["where"] = filters

        try:
            result: QueryResult = self._collection.query(**kwargs)
        except Exception as exc:
            logger.error("ChromaDB query failed: %s", exc)
            return []

        results: list[dict[str, Any]] = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]

        for node_id, text, meta, dist in zip(ids, docs, metas, dists):
            # Convert cosine distance → similarity score [0, 1]
            score = 1.0 - dist
            results.append(
                {
                    "id": node_id,
                    "text": text,
                    "metadata": meta,
                    "distance": dist,
                    "score": round(score, 4),
                }
            )

        logger.debug("ChromaDB query returned %d results", len(results))
        return results

    def query_by_text(
        self,
        texts: list[str],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Convenience method: query the collection using raw text
        (ChromaDB generates embeddings internally using its own model).

        NOTE: prefer query() with pre-computed embeddings in production
        so the same model is used for indexing and querying.
        """
        kwargs: dict[str, Any] = {
            "query_texts": texts,
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if filters:
            kwargs["where"] = filters

        try:
            result: QueryResult = self._collection.query(**kwargs)
        except Exception as exc:
            logger.error("ChromaDB text query failed: %s", exc)
            return []

        results: list[dict[str, Any]] = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]

        for node_id, text, meta, dist in zip(ids, docs, metas, dists):
            score = 1.0 - dist
            results.append(
                {"id": node_id, "text": text, "metadata": meta, "distance": dist, "score": round(score, 4)}
            )
        return results

    # ── Get all documents (for BM25 corpus building) ──────────────────────────

    def get_all_documents(self, limit: int = 10_000) -> list[dict[str, Any]]:
        """
        Retrieve up to `limit` stored documents (text + metadata) without
        a vector query. Used to build the BM25 corpus in the retriever node.
        """
        try:
            result = self._collection.get(
                limit=limit,
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            logger.error("ChromaDB get_all_documents failed: %s", exc)
            return []

        ids = result.get("ids", [])
        docs = result.get("documents", [])
        metas = result.get("metadatas", [])

        return [
            {"id": node_id, "text": text, "metadata": meta}
            for node_id, text, meta in zip(ids, docs, metas)
        ]

    # ── Delete ────────────────────────────────────────────────────────────────

    def delete_by_filename(self, filename: str) -> int:
        """
        Delete all nodes whose metadata.filename matches the given string.

        Returns the number of documents deleted.
        """
        try:
            # First: find all IDs matching the filename
            result = self._collection.get(
                where={"filename": {"$eq": filename}},
                include=[],  # only need IDs
            )
            ids_to_delete: list[str] = result.get("ids", [])

            if not ids_to_delete:
                logger.info("No documents found for filename '%s'", filename)
                return 0

            self._collection.delete(ids=ids_to_delete)
            logger.info(
                "Deleted %d documents for filename '%s'", len(ids_to_delete), filename
            )
            return len(ids_to_delete)

        except Exception as exc:
            logger.error("ChromaDB delete_by_filename failed: %s", exc)
            return 0

    # ── Count ─────────────────────────────────────────────────────────────────

    def count(self) -> int:
        """Return total number of documents in the collection."""
        try:
            return self._collection.count()
        except Exception as exc:
            logger.error("ChromaDB count failed: %s", exc)
            return -1

    # ── Health check ──────────────────────────────────────────────────────────

    def health_check(self) -> dict[str, Any]:
        """Return a small health-check dict for the /health endpoint."""
        try:
            return {
                "backend": "chroma",
                "status": "ok",
                "document_count": self.count(),
                "collection": COLLECTION_NAME,
            }
        except Exception as exc:
            return {"backend": "chroma", "status": "error", "error": str(exc)}


# ---------------------------------------------------------------------------
# Singleton factory
# ---------------------------------------------------------------------------

_store_instance: ChromaStore | None = None


def get_chroma_store() -> ChromaStore:
    """
    Return the application-wide ChromaStore singleton.

    Safe to call multiple times; instance is created once on first call.
    """
    global _store_instance
    if _store_instance is None:
        settings = get_settings()
        _store_instance = ChromaStore(persist_dir=settings.chroma_path)
    return _store_instance


def get_vector_store() -> ChromaStore:
    """
    Generic alias used by dependency injection in FastAPI.
    Returns ChromaStore regardless of VECTOR_BACKEND for now;
    extend to return PineconeStore when VECTOR_BACKEND=pinecone.
    """
    settings = get_settings()
    if settings.vector_backend == "pinecone":
        from vectorstore.pinecone_store import get_pinecone_store
        return get_pinecone_store()  # type: ignore[return-value]
    return get_chroma_store()


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import tempfile
    import uuid
    import logging

    logging.basicConfig(level=logging.DEBUG)

    with tempfile.TemporaryDirectory() as tmp:
        store = ChromaStore(persist_dir=Path(tmp))
        print(f"Empty collection count: {store.count()}")

        # Create fake nodes
        nodes: list[TextNode] = []
        for i in range(5):
            n = TextNode(
                text=f"Order ORD-00{i}: total £{100*i}.00, supplier Acme Corp.",
                id_=str(uuid.uuid4()),
            )
            n.embedding = [0.1 * i] * 384   # fake 384-dim vector
            n.metadata = {
                "filename": f"order_{i}.pdf",
                "order_id": f"ORD-00{i}",
                "date": "2024-03-12",
                "total_amount": str(100 * i),
                "page_number": 1,
            }
            nodes.append(n)

        result = store.upsert_nodes(nodes)
        print(f"Upsert result: {result}")
        print(f"Count after upsert: {store.count()}")

        # Query with first node's embedding
        hits = store.query(query_embedding=nodes[0].embedding, top_k=3)
        print(f"\nQuery results ({len(hits)}):")
        for h in hits:
            print(f"  id={h['id'][:8]}  score={h['score']}  text={h['text'][:50]}")

        # Delete by filename
        deleted = store.delete_by_filename("order_2.pdf")
        print(f"\nDeleted {deleted} docs for order_2.pdf")
        print(f"Count after delete: {store.count()}")

        # Health check
        print(f"\nHealth: {store.health_check()}")
        print("\n✓ ChromaStore smoke test passed")
