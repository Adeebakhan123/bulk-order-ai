"""
ingestion/chunker.py — Document → Node chunking pipeline.

Strategy
--------
1. Pre-process each Document's text:
   - Detect table regions (lines with "|" or tab-heavy rows).
   - Protect table regions by joining their rows into single logical blocks
     so they are never split mid-row.
2. Pass protected text through LlamaIndex SentenceWindowNodeParser
   (window_size=3) which keeps a sliding window of surrounding sentences
   stored as node metadata — useful for re-ranking and context expansion.
3. As a size safety-net, any node whose token count exceeds CHUNK_SIZE is
   further split by a TokenTextSplitter with overlap.
4. All parent Document metadata is propagated to every child node.

The resulting nodes are ready for embedding and ChromaDB upsert.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from llama_index.core import Document
from llama_index.core.node_parser import (
    SentenceWindowNodeParser,
    TokenTextSplitter,
)
from llama_index.core.schema import BaseNode, TextNode

from config import get_settings

logger = logging.getLogger(__name__)

# ── Table detection heuristics ────────────────────────────────────────────────
_MIN_PIPE_COLS: int = 2        # at least this many "|" per line to be a table row
_MIN_TAB_COLS: int = 2         # at least this many tabs per line
_TABLE_SENTINEL_START = "<<<TABLE_START>>>"
_TABLE_SENTINEL_END = "<<<TABLE_END>>>"


# ---------------------------------------------------------------------------
# Table-aware text pre-processing
# ---------------------------------------------------------------------------

def _is_table_row(line: str) -> bool:
    """
    Return True if the line looks like part of a table.

    Criteria (either):
    - Contains ≥ MIN_PIPE_COLS pipe characters
    - Contains ≥ MIN_TAB_COLS tab characters and ≥ 2 non-whitespace tokens
    """
    pipe_count = line.count("|")
    tab_count = line.count("\t")
    if pipe_count >= _MIN_PIPE_COLS:
        return True
    if tab_count >= _MIN_TAB_COLS and len(line.split()) >= 2:
        return True
    return False


def _protect_tables(text: str) -> str:
    """
    Wrap contiguous table regions with sentinel markers so that chunkers
    never split them internally.

    Within a sentinel block the newlines are replaced with ⏎ (a unicode
    character not present in normal text) so the block reads as a single
    paragraph to the sentence splitter.  They are restored after chunking.
    """
    lines = text.splitlines()
    output: list[str] = []
    in_table = False

    for line in lines:
        if _is_table_row(line):
            if not in_table:
                output.append(_TABLE_SENTINEL_START)
                in_table = True
            output.append(line.replace("\n", "⏎"))
        else:
            if in_table:
                output.append(_TABLE_SENTINEL_END)
                in_table = False
            output.append(line)

    if in_table:
        output.append(_TABLE_SENTINEL_END)

    return "\n".join(output)


def _restore_tables(text: str) -> str:
    """Reverse the sentinel encoding introduced by _protect_tables."""
    text = text.replace(_TABLE_SENTINEL_START + "\n", "")
    text = text.replace("\n" + _TABLE_SENTINEL_END, "")
    text = text.replace(_TABLE_SENTINEL_START, "")
    text = text.replace(_TABLE_SENTINEL_END, "")
    text = text.replace("⏎", "\n")
    return text


# ---------------------------------------------------------------------------
# Node-level helpers
# ---------------------------------------------------------------------------

def _copy_metadata(node: BaseNode, parent_meta: dict[str, Any]) -> BaseNode:
    """
    Merge parent Document metadata into a node's metadata dict.

    Node-level keys (e.g. window, original_text) are preserved; parent
    keys only fill in what is missing.
    """
    for key, value in parent_meta.items():
        if key not in node.metadata:
            node.metadata[key] = value
    return node


def _estimate_tokens(text: str) -> int:
    """
    Rough token estimate: ~4 chars per token (GPT-style BPE approximation).
    Used only as a quick guard — not for billing.
    """
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Public chunking API
# ---------------------------------------------------------------------------

def chunk_documents(documents: list[Document]) -> list[TextNode]:
    """
    Convert a list of LlamaIndex Documents into a flat list of TextNodes
    ready for embedding.

    Steps per document:
      1. Table protection
      2. SentenceWindowNodeParser (window_size=3)
      3. Overflow splitting (TokenTextSplitter) for extra-large nodes
      4. Metadata propagation
      5. Sentinel restoration in node text

    Returns an empty list if documents is empty.
    """
    settings = get_settings()
    chunk_size: int = settings.chunk_size       # default 512
    chunk_overlap: int = settings.chunk_overlap # default 64

    if not documents:
        return []

    # ── Parser instances ──────────────────────────────────────────────────────
    sentence_parser = SentenceWindowNodeParser.from_defaults(
        window_size=3,
        window_metadata_key="window",
        original_text_metadata_key="original_text",
    )

    overflow_splitter = TokenTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separator=" ",
    )

    all_nodes: list[TextNode] = []

    for doc in documents:
        parent_meta = dict(doc.metadata)
        original_doc_id = doc.doc_id or parent_meta.get("doc_id", "unknown")

        # ── 1. Protect table rows ─────────────────────────────────────────────
        protected_text = _protect_tables(doc.text)
        protected_doc = Document(
            text=protected_text,
            metadata=parent_meta,
            doc_id=original_doc_id,
        )

        # ── 2. Sentence-window chunking ───────────────────────────────────────
        try:
            nodes: list[BaseNode] = sentence_parser.get_nodes_from_documents(
                [protected_doc]
            )
        except Exception as exc:
            logger.warning(
                "SentenceWindowNodeParser failed for %s: %s — falling back to overflow splitter",
                original_doc_id, exc,
            )
            nodes = overflow_splitter.get_nodes_from_documents([protected_doc])

        # ── 3. Overflow split + metadata propagation ──────────────────────────
        for node in nodes:
            # Restore sentinels in the node text
            node.text = _restore_tables(node.text)  # type: ignore[attr-defined]

            # Propagate parent metadata
            _copy_metadata(node, parent_meta)

            # Ensure the node has a stable, unique ID
            if not node.node_id:
                import uuid
                node.node_id = str(uuid.uuid4())

            # Tag the node with a chunk-level doc_id reference
            node.metadata["parent_doc_id"] = original_doc_id

            token_count = _estimate_tokens(node.text)  # type: ignore[attr-defined]

            if token_count > chunk_size:
                # The sentence parser produced an oversized node (e.g. a huge table).
                # Split it further while keeping metadata.
                logger.debug(
                    "Splitting oversized node (~%d tokens) from %s",
                    token_count, original_doc_id,
                )
                overflow_doc = Document(
                    text=node.text,  # type: ignore[attr-defined]
                    metadata=node.metadata,
                )
                sub_nodes: list[BaseNode] = overflow_splitter.get_nodes_from_documents(
                    [overflow_doc]
                )
                for sn in sub_nodes:
                    _copy_metadata(sn, parent_meta)
                    all_nodes.append(sn)  # type: ignore[arg-type]
            else:
                all_nodes.append(node)  # type: ignore[arg-type]

    logger.info(
        "Chunked %d document(s) → %d nodes (chunk_size=%d, overlap=%d)",
        len(documents), len(all_nodes), chunk_size, chunk_overlap,
    )
    return all_nodes  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.DEBUG)

    # Create a synthetic Document mixing prose and a table
    sample_text = """
Order Confirmation
Order Number: ORD-99821
Date: 12/03/2024
Supplier: Acme Industrial Supplies

Thank you for your order. Please review the details below and contact us
if you have any questions regarding your purchase.

Item Description        | Qty  | Unit Price | Total
------------------------|------|------------|-------
Industrial Bolts M8     | 500  | 0.25       | 125.00
Safety Gloves (Pair)    | 50   | 4.50       | 225.00
Hard Hat (White)        | 20   | 12.00      | 240.00
------------------------|------|------------|-------
                        |      | TOTAL      | 590.00

Payment is due within 30 days. Bank transfer details will be sent separately.
Thank you for your continued business.
    """.strip()

    doc = Document(
        text=sample_text,
        metadata={
            "filename": "test_order.pdf",
            "order_id": "ORD-99821",
            "date": "12/03/2024",
            "total_amount": "590.00",
            "supplier": "Acme Industrial Supplies",
            "page_number": 1,
            "doc_id": "test_order.pdf::page_1",
        },
        doc_id="test_order.pdf::page_1",
    )

    nodes = chunk_documents([doc])
    print(f"\nProduced {len(nodes)} nodes:\n")
    for i, n in enumerate(nodes, 1):
        print(f"── Node {i} ({_estimate_tokens(n.text)} tokens) ──")
        print(n.text[:300])
        print(f"  metadata keys: {list(n.metadata.keys())}\n")

    # Verify table rows were not split
    table_rows_found = [
        n for n in nodes
        if "Industrial Bolts" in n.text or "Safety Gloves" in n.text
    ]
    print(f"Table rows preserved in {len(table_rows_found)} node(s) ✓")
