"""
graph/state.py — LangGraph state schema.

The GraphState TypedDict is the single shared object that flows through
every node in the StateGraph.  All fields must be JSON-serialisable so
the state can be persisted by MemorySaver and stored in SQLite.
"""

from __future__ import annotations

from typing import Any, TypedDict


class Message(TypedDict):
    """A single turn in a conversation (user or assistant)."""
    role: str          # "user" | "assistant"
    content: str
    sources: list[str] # list of source filenames cited (empty for user turns)


class GraphState(TypedDict, total=False):
    """
    Full state passed between LangGraph nodes.

    Fields marked with a default comment are optional and may not be
    populated in early nodes of the graph.
    """

    # ── Input ────────────────────────────────────────────────────────────────
    query: str                        # raw user query (always set on entry)
    session_id: str                   # conversation session identifier

    # ── Query understanding node outputs ─────────────────────────────────────
    intent: str                       # "lookup" | "aggregate" | "compare" | "unknown"
    rewritten_query: str              # cleaned / expanded query for retrieval
    filters: dict[str, Any]          # metadata filters parsed from query

    # ── Retriever node outputs ────────────────────────────────────────────────
    retrieved_chunks: list[dict[str, Any]]  # list of {id, text, metadata, score}

    # ── Generator node outputs ────────────────────────────────────────────────
    response: str                     # final assistant response text
    sources: list[str]                # deduplicated list of cited filenames

    # ── Memory node ───────────────────────────────────────────────────────────
    chat_history: list[Message]       # recent turns (trimmed to MAX_CHAT_HISTORY)

    # ── Error propagation ────────────────────────────────────────────────────
    error: str | None                 # set if any node encounters a fatal error
