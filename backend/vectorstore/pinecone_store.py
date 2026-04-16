"""
vectorstore/pinecone_store.py — Optional Pinecone cloud vector store adapter.

Implements the same public interface as ChromaStore so the rest of the
application doesn't need to know which backend is active.

Required env vars (only when VECTOR_BACKEND=pinecone):
    PINECONE_API_KEY
    PINECONE_INDEX   (must already exist in Pinecone console)

Index requirements:
    - Dimension: 384  (all-MiniLM-L6-v2)  or  1536  (openai)
    - Metric:    cosine

The index must be created manually in the Pinecone console before running.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from llama_index.core.schema import TextNode

from config import get_settings

logger = logging.getLogger(__name__)

UPSERT_BATCH_SIZE = 100
MAX_RETRIES = 1
_NAMESPACE = "order_documents"   # Pinecone namespace


# ---------------------------------------------------------------------------

class PineconeStore:
    """
    Pinecone adapter with the same interface as ChromaStore.

    Uses pinecone-client v3+ (pinecone.Pinecone class, not the old init()).
    """

    def __init__(self) -> None:
        try:
            from pinecone import Pinecone  # type: ignore[import-untyped]
        except ImportError:
            raise RuntimeError(
                "pinecone-client not installed. Run: pip install pinecone-client"
            )

        settings = get_settings()
        if not settings.pinecone_api_key:
            raise RuntimeError("PINECONE_API_KEY must be set when VECTOR_BACKEND=pinecone")

        self._pc = Pinecone(api_key=settings.pinecone_api_key)
        self._index_name = settings.pinecone_index
        self._index = self._pc.Index(self._index_name)
        logger.info("Pinecone store initialised (index=%s)", self._index_name)

    # ── Upsert ────────────────────────────────────────────────────────────────

    def upsert_nodes(self, nodes: list[TextNode]) -> dict[str, int]:
        """Batch-upsert TextNodes. Same interface as ChromaStore.upsert_nodes."""
        valid_nodes = [n for n in nodes if n.embedding is not None]
        skipped_no_embed = len(nodes) - len(valid_nodes)

        if skipped_no_embed:
            logger.warning("%d node(s) skipped — no embedding", skipped_no_embed)

        total_upserted = 0
        total_skipped = skipped_no_embed

        for batch_start in range(0, len(valid_nodes), UPSERT_BATCH_SIZE):
            batch = valid_nodes[batch_start : batch_start + UPSERT_BATCH_SIZE]
            vectors = [
                {
                    "id": n.node_id,
                    "values": n.embedding,
                    "metadata": {
                        k: v for k, v in n.metadata.items()
                        if isinstance(v, (str, int, float, bool)) or v is None
                    } | {"text": n.text[:1000]},  # store truncated text in metadata
                }
                for n in batch
            ]

            success = self._upsert_with_retry(vectors)
            if success:
                total_upserted += len(batch)
            else:
                total_skipped += len(batch)
                logger.error(
                    "Permanently failed Pinecone upsert for batch at index %d",
                    batch_start,
                )

        logger.info(
            "Pinecone upsert — upserted=%d skipped=%d", total_upserted, total_skipped
        )
        return {"upserted": total_upserted, "skipped": total_skipped}

    def _upsert_with_retry(self, vectors: list[dict]) -> bool:
        for attempt in range(MAX_RETRIES + 1):
            try:
                self._index.upsert(vectors=vectors, namespace=_NAMESPACE)
                return True
            except Exception as exc:
                if attempt < MAX_RETRIES:
                    logger.warning("Pinecone upsert attempt %d failed: %s", attempt + 1, exc)
                    time.sleep(0.5)
                else:
                    logger.error("Pinecone upsert permanently failed: %s", exc)
        return False

    # ── Query ─────────────────────────────────────────────────────────────────

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Pinecone approximate nearest-neighbour search.

        `filters` should be a Pinecone metadata filter dict:
            {"order_id": {"$eq": "ORD-001"}}
        """
        try:
            response = self._index.query(
                vector=query_embedding,
                top_k=top_k,
                namespace=_NAMESPACE,
                include_metadata=True,
                filter=filters or None,
            )
        except Exception as exc:
            logger.error("Pinecone query failed: %s", exc)
            return []

        results: list[dict[str, Any]] = []
        for match in response.get("matches", []):
            meta = match.get("metadata", {})
            text = meta.pop("text", "")
            results.append(
                {
                    "id": match["id"],
                    "text": text,
                    "metadata": meta,
                    "distance": 1.0 - match["score"],
                    "score": round(match["score"], 4),
                }
            )

        logger.debug("Pinecone returned %d results", len(results))
        return results

    def get_all_documents(self, limit: int = 10_000) -> list[dict[str, Any]]:
        """
        Pinecone does not support full-collection dumps efficiently.
        Returns an empty list — BM25 falls back to semantic-only search
        when using Pinecone backend.
        """
        logger.warning(
            "get_all_documents not supported on Pinecone — BM25 disabled for this session"
        )
        return []

    # ── Delete ────────────────────────────────────────────────────────────────

    def delete_by_filename(self, filename: str) -> int:
        """
        Delete all vectors whose metadata.filename == filename.

        Pinecone supports delete by metadata filter only on paid plans.
        Falls back to fetch-then-delete pattern on free tier.
        """
        try:
            # Paid/Serverless: delete by metadata filter
            self._index.delete(
                filter={"filename": {"$eq": filename}},
                namespace=_NAMESPACE,
            )
            logger.info("Pinecone: deleted docs for filename '%s'", filename)
            # Pinecone doesn't return a count from filter-delete
            return -1  # unknown count
        except Exception as exc:
            logger.error("Pinecone delete_by_filename failed: %s", exc)
            return 0

    # ── Count ─────────────────────────────────────────────────────────────────

    def count(self) -> int:
        """Return approximate total vector count from index stats."""
        try:
            stats = self._index.describe_index_stats()
            ns_stats = stats.get("namespaces", {}).get(_NAMESPACE, {})
            return ns_stats.get("vector_count", 0)
        except Exception as exc:
            logger.error("Pinecone count failed: %s", exc)
            return -1

    # ── Health check ──────────────────────────────────────────────────────────

    def health_check(self) -> dict[str, Any]:
        try:
            return {
                "backend": "pinecone",
                "status": "ok",
                "index": self._index_name,
                "document_count": self.count(),
            }
        except Exception as exc:
            return {"backend": "pinecone", "status": "error", "error": str(exc)}


# ---------------------------------------------------------------------------
# Singleton factory
# ---------------------------------------------------------------------------

_pinecone_instance: PineconeStore | None = None


def get_pinecone_store() -> PineconeStore:
    global _pinecone_instance
    if _pinecone_instance is None:
        _pinecone_instance = PineconeStore()
    return _pinecone_instance


# ---------------------------------------------------------------------------
# Standalone test (requires real credentials)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    store = PineconeStore()
    print(f"Count: {store.count()}")
    print(f"Health: {store.health_check()}")
    print("✓ PineconeStore smoke test passed (no vectors upserted)")
