"""
ingestion/embedder.py — HuggingFace / OpenAI embedding wrapper.

Responsibilities
----------------
- Load the embedding model once (singleton) and reuse across batches.
- Embed a list of TextNode objects in batches of EMBED_BATCH_SIZE.
- Attach the resulting vector to node.embedding in-place.
- Log ETA per batch so job status can surface progress.

Supports two backends (selected via EMBED_MODEL env var):
  "all-MiniLM-L6-v2"  → SentenceTransformer loaded locally (default, free)
  "openai"            → OpenAI text-embedding-3-small via API
"""

from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import Protocol

from llama_index.core.schema import TextNode

from config import get_settings

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE: int = 64          # nodes per embedding batch
_VECTOR_DIM_MINIML: int = 384       # dimension for all-MiniLM-L6-v2
_OPENAI_EMBED_MODEL = "text-embedding-3-small"


# ---------------------------------------------------------------------------
# Embedder protocol — both backends satisfy this interface
# ---------------------------------------------------------------------------

class Embedder(Protocol):
    """Minimal protocol satisfied by both HF and OpenAI embedder classes."""

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per text string."""
        ...

    @property
    def dimension(self) -> int:
        """Embedding vector length."""
        ...


# ---------------------------------------------------------------------------
# HuggingFace (sentence-transformers) backend
# ---------------------------------------------------------------------------

class HuggingFaceEmbedder:
    """
    Wraps a SentenceTransformer model for local CPU/GPU embedding.

    The model is downloaded once and cached by sentence-transformers in
    ~/.cache/huggingface/hub/.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        logger.info("Loading HuggingFace embedding model: %s", model_name)
        from sentence_transformers import SentenceTransformer  # lazy import

        self._model = SentenceTransformer(model_name)
        self._model_name = model_name
        logger.info("Model loaded ✓  (dim=%d)", self._model.get_sentence_embedding_dimension())

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of strings.  Returns list of float lists (not numpy arrays)
        so they are JSON-serialisable and compatible with ChromaDB.
        """
        vectors = self._model.encode(
            texts,
            batch_size=EMBED_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,  # cosine == dot-product when normalised
        )
        return [v.tolist() for v in vectors]

    @property
    def dimension(self) -> int:
        return self._model.get_sentence_embedding_dimension()  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# OpenAI backend
# ---------------------------------------------------------------------------

class OpenAIEmbedder:
    """
    Wraps OpenAI's text-embedding-3-small model via the openai Python package.

    Requires OPENAI_API_KEY in env.
    """

    def __init__(self) -> None:
        try:
            from openai import OpenAI  # lazy import
        except ImportError:
            raise RuntimeError(
                "openai package not installed. Run: pip install openai"
            )

        settings = get_settings()
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY must be set when EMBED_MODEL=openai")

        self._client = OpenAI(api_key=settings.openai_api_key)
        self._model = _OPENAI_EMBED_MODEL
        self._dim = 1536  # text-embedding-3-small output dimension
        logger.info("OpenAI embedder initialised (model=%s)", self._model)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(
            model=self._model,
            input=texts,
        )
        # Sort by index to guarantee order matches input
        items = sorted(response.data, key=lambda x: x.index)
        return [item.embedding for item in items]

    @property
    def dimension(self) -> int:
        return self._dim


# ---------------------------------------------------------------------------
# Factory — returns cached singleton
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """
    Return the configured embedding backend, loaded once per process.

    Thread-safe because lru_cache on a module-level function is safe in CPython
    and the model load happens before any concurrent requests start.
    """
    settings = get_settings()
    model_name = settings.embed_model

    if model_name == "openai":
        return OpenAIEmbedder()
    else:
        # Default: HuggingFace sentence-transformers
        return HuggingFaceEmbedder(model_name=model_name)


# ---------------------------------------------------------------------------
# Main public function: embed nodes in-place
# ---------------------------------------------------------------------------

def embed_nodes(
    nodes: list[TextNode],
    batch_size: int = EMBED_BATCH_SIZE,
) -> list[TextNode]:
    """
    Compute embeddings for a list of TextNodes and attach them in-place.

    - Processes nodes in batches of `batch_size`.
    - Logs ETA after each batch so job-status polling can surface progress.
    - Skips nodes with empty text (logs a warning).
    - Returns the same list (mutated) for chaining convenience.

    Usage::
        nodes = chunk_documents(documents)
        embed_nodes(nodes)          # embeddings now on node.embedding
    """
    embedder = get_embedder()
    total = len(nodes)

    if total == 0:
        logger.warning("embed_nodes called with empty node list")
        return nodes

    # Filter out nodes with empty text to avoid API errors
    valid_indices: list[int] = []
    for i, node in enumerate(nodes):
        if node.text and node.text.strip():
            valid_indices.append(i)
        else:
            logger.warning("Node %s has empty text — skipping embedding", node.node_id)

    logger.info("Embedding %d/%d nodes in batches of %d", len(valid_indices), total, batch_size)

    t_start = time.monotonic()
    embedded_count = 0

    for batch_start in range(0, len(valid_indices), batch_size):
        batch_indices = valid_indices[batch_start : batch_start + batch_size]
        batch_texts = [nodes[i].text for i in batch_indices]

        try:
            vectors = embedder.embed_batch(batch_texts)
        except Exception as exc:
            logger.error(
                "Embedding batch %d–%d failed: %s",
                batch_start, batch_start + len(batch_indices) - 1, exc,
            )
            # Assign None embeddings for failed batch — upsert will skip them
            for i in batch_indices:
                nodes[i].embedding = None  # type: ignore[assignment]
            continue

        for node_idx, vector in zip(batch_indices, vectors):
            nodes[node_idx].embedding = vector

        embedded_count += len(batch_indices)
        elapsed = time.monotonic() - t_start
        rate = embedded_count / elapsed if elapsed > 0 else 0
        remaining = len(valid_indices) - embedded_count
        eta_s = remaining / rate if rate > 0 else 0

        logger.info(
            "Embedded %d/%d nodes  |  %.1f nodes/s  |  ETA %.0fs",
            embedded_count, len(valid_indices), rate, eta_s,
        )

    return nodes


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)

    from llama_index.core.schema import TextNode as TN

    print("Loading embedder…")
    embedder = get_embedder()
    print(f"  Backend  : {type(embedder).__name__}")
    print(f"  Dimension: {embedder.dimension}")

    # Create dummy nodes
    sample_texts = [
        "Order ORD-001: 500 units of M8 bolts at £0.25 each.",
        "Supplier: Acme Industrial Supplies, payment due 30 days.",
        "Total amount payable: £590.00 including VAT.",
        "Delivery expected 2024-03-20 to warehouse B.",
    ]
    nodes = [TN(text=t, id_=f"node-{i}") for i, t in enumerate(sample_texts)]

    embed_nodes(nodes, batch_size=2)

    print("\nResults:")
    for node in nodes:
        if node.embedding:
            print(f"  [{node.id_}] dim={len(node.embedding)}  first3={node.embedding[:3]}")
        else:
            print(f"  [{node.id_}] ❌ no embedding")

    print("\n✓ embedder test complete")
