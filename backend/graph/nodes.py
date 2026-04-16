"""
graph/nodes.py — LangGraph node implementations.

Nodes
-----
1. query_understanding — intent detection, filter extraction, query rewriting
2. retriever          — hybrid BM25 + semantic search with RRF merge
3. generator          — LLM response generation with streaming
4. memory             — persist turn to DB, trim history
5. sql_aggregator     — stub for aggregate queries (v1)

Each node is an async function:  async def node_name(state: GraphState) -> GraphState
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, AsyncGenerator

from graph.state import GraphState, Message
from config import get_settings

logger = logging.getLogger(__name__)

settings = get_settings()

# ── Regex helpers for filter extraction ──────────────────────────────────────
_RE_ORDER_ID_FILTER = re.compile(
    r"\b(?:order\s*(?:#|no\.?|id)?\s*:?\s*)([A-Z0-9\-]{4,20})\b", re.IGNORECASE
)
_RE_DATE_RANGE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\s+(\d{4})\b",
    re.IGNORECASE,
)
_RE_SUPPLIER = re.compile(
    r"\b(?:from|by|supplier|vendor)\s+([A-Za-z][A-Za-z0-9 &.,'-]{2,40})",
    re.IGNORECASE,
)
_MONTH_MAP = {
    "jan": "01", "feb": "02", "mar": "03", "apr": "04",
    "may": "05", "jun": "06", "jul": "07", "aug": "08",
    "sep": "09", "oct": "10", "nov": "11", "dec": "12",
}


def _month_abbr(month_str: str) -> str:
    return _MONTH_MAP.get(month_str[:3].lower(), "01")


# ---------------------------------------------------------------------------
# Node 1 — query_understanding
# ---------------------------------------------------------------------------

async def query_understanding(state: GraphState) -> GraphState:
    """
    Detect intent, extract metadata filters, and rewrite the query for retrieval.

    Uses regex for deterministic extraction and a lightweight heuristic for
    intent detection (no LLM call here to keep latency low).

    Intent rules:
        "aggregate" — query contains aggregation keywords (total, sum, count, how many)
        "compare"   — query contains comparison keywords (vs, compare, difference)
        "lookup"    — default for specific order/document lookups
        "unknown"   — cannot determine intent
    """
    query: str = state.get("query", "").strip()
    if not query:
        return {**state, "intent": "unknown", "rewritten_query": query, "filters": {}, "error": "Empty query"}

    q_lower = query.lower()

    # ── Intent detection ─────────────────────────────────────────────────────
    aggregate_kw = {"total", "sum", "count", "how many", "aggregate", "statistics", "average", "avg"}
    compare_kw = {"compare", "vs", "versus", "difference between", "which is higher", "which is lower"}

    if any(kw in q_lower for kw in aggregate_kw):
        intent = "aggregate"
    elif any(kw in q_lower for kw in compare_kw):
        intent = "compare"
    elif any(kw in q_lower for kw in {"order", "invoice", "purchase", "receipt", "delivery"}):
        intent = "lookup"
    else:
        intent = "lookup"   # safe default

    # ── Filter extraction ────────────────────────────────────────────────────
    filters: dict[str, Any] = {}

    order_match = _RE_ORDER_ID_FILTER.search(query)
    if order_match:
        filters["order_id"] = {"$eq": order_match.group(1).upper()}

    date_match = _RE_DATE_RANGE.search(query)
    if date_match:
        month_str = date_match.group(1)
        year_str = date_match.group(2)
        month_num = _month_abbr(month_str)
        # Store as a prefix string filter on date field
        filters["_date_prefix"] = f"{year_str}-{month_num}"   # used internally in retriever

    supplier_match = _RE_SUPPLIER.search(query)
    if supplier_match:
        filters["supplier"] = {"$eq": supplier_match.group(1).strip()}

    # ── Query rewriting ───────────────────────────────────────────────────────
    # Expand vague pronouns and normalise
    rewritten = query
    replacements = [
        (r"\bthis order\b", "the order"),
        (r"\bthis invoice\b", "the invoice"),
        (r"\bshow me\b", "list"),
        (r"\btell me about\b", "describe"),
        (r"\bwhat(?:'s| is) the\b", "find the"),
    ]
    for pattern, replacement in replacements:
        rewritten = re.sub(pattern, replacement, rewritten, flags=re.IGNORECASE)

    # If an order_id was found, prepend it for clarity
    if order_match:
        order_id_val = order_match.group(1).upper()
        if order_id_val not in rewritten.upper():
            rewritten = f"{order_id_val}: {rewritten}"

    logger.info(
        "[query_understanding] intent=%s  filters=%s  rewritten=%r",
        intent, list(filters.keys()), rewritten[:80],
    )

    return {
        **state,
        "intent": intent,
        "rewritten_query": rewritten,
        "filters": filters,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Node 2 — retriever (hybrid BM25 + semantic with RRF)
# ---------------------------------------------------------------------------

def _reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    k: int = 60,
) -> list[dict[str, Any]]:
    """
    Merge multiple ranked result lists using Reciprocal Rank Fusion.

    RRF score(d) = Σ  1 / (k + rank_i(d))

    Returns a single list sorted by descending RRF score.
    """
    scores: dict[str, float] = {}
    docs_by_id: dict[str, dict[str, Any]] = {}

    for ranked_list in ranked_lists:
        for rank, doc in enumerate(ranked_list, start=1):
            doc_id = doc["id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            docs_by_id[doc_id] = doc

    merged = sorted(docs_by_id.values(), key=lambda d: scores[d["id"]], reverse=True)
    # Attach RRF score for transparency
    for doc in merged:
        doc["rrf_score"] = round(scores[doc["id"]], 6)

    return merged


async def retriever(state: GraphState) -> GraphState:
    """
    Hybrid retrieval: semantic (ChromaDB cosine) + keyword (BM25) merged with RRF.

    Falls back to semantic-only if BM25 corpus is unavailable (e.g. Pinecone).
    Applies metadata filters extracted in query_understanding.
    """
    from ingestion.embedder import get_embedder
    from vectorstore.chroma_store import get_vector_store
    from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

    rewritten_query: str = state.get("rewritten_query") or state.get("query", "")
    filters: dict[str, Any] = state.get("filters", {})
    top_k: int = settings.top_k_retrieval

    if not rewritten_query.strip():
        logger.warning("[retriever] empty query — returning no results")
        return {**state, "retrieved_chunks": []}

    store = get_vector_store()
    embedder = get_embedder()

    # Build ChromaDB-compatible where filter (exclude internal keys)
    chroma_filters: dict[str, Any] | None = None
    chroma_filter_parts = {
        k: v for k, v in filters.items()
        if not k.startswith("_") and k != "supplier"  # supplier is text, not exact
    }
    if len(chroma_filter_parts) == 1:
        chroma_filters = chroma_filter_parts
    elif len(chroma_filter_parts) > 1:
        chroma_filters = {"$and": [{k: v} for k, v in chroma_filter_parts.items()]}

    # ── Semantic search ──────────────────────────────────────────────────────
    loop = asyncio.get_event_loop()
    query_vector: list[float] = await loop.run_in_executor(
        None, lambda: embedder.embed_batch([rewritten_query])[0]
    )
    semantic_results: list[dict[str, Any]] = await loop.run_in_executor(
        None, lambda: store.query(query_vector, top_k=top_k * 2, filters=chroma_filters)
    )

    # ── BM25 keyword search ───────────────────────────────────────────────────
    bm25_results: list[dict[str, Any]] = []
    try:
        all_docs: list[dict[str, Any]] = await loop.run_in_executor(
            None, lambda: store.get_all_documents(limit=10_000)
        )
        if all_docs:
            corpus_texts = [d["text"] for d in all_docs]
            tokenised_corpus = [t.lower().split() for t in corpus_texts]
            bm25 = BM25Okapi(tokenised_corpus)
            tokenised_query = rewritten_query.lower().split()
            scores = bm25.get_scores(tokenised_query)

            # Get top_k*2 by BM25 score
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: top_k * 2]
            bm25_results = [
                {
                    **all_docs[i],
                    "score": round(float(scores[i]), 4),
                }
                for i in top_indices
                if scores[i] > 0
            ]
    except Exception as exc:
        logger.warning("[retriever] BM25 failed, using semantic only: %s", exc)

    # ── Merge with RRF ────────────────────────────────────────────────────────
    if bm25_results:
        merged = _reciprocal_rank_fusion([semantic_results, bm25_results])
    else:
        merged = semantic_results

    # Apply date prefix filter post-retrieval (can't do this in ChromaDB $where easily)
    date_prefix = filters.get("_date_prefix")
    if date_prefix:
        merged = [
            r for r in merged
            if str(r.get("metadata", {}).get("date", "")).startswith(date_prefix)
        ]

    # Apply supplier text filter (substring match)
    supplier_filter = filters.get("supplier", {}).get("$eq") if isinstance(filters.get("supplier"), dict) else None
    if supplier_filter:
        merged = [
            r for r in merged
            if supplier_filter.lower() in str(r.get("metadata", {}).get("supplier", "")).lower()
        ]

    final_chunks = merged[:top_k]

    logger.info(
        "[retriever] semantic=%d BM25=%d merged=%d final=%d",
        len(semantic_results), len(bm25_results), len(merged), len(final_chunks),
    )

    return {**state, "retrieved_chunks": final_chunks}


# ---------------------------------------------------------------------------
# Node 3 — generator
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are an intelligent order management assistant.
You have access to a database of purchase orders, invoices, and delivery documents.
Answer the user's question using ONLY the context provided below.
If the answer is not in the context, say "I don't have enough information to answer that."
Always cite the source document filename(s) at the end of your response using [Source: filename.pdf] format.
Be precise with numbers, dates, and order IDs."""


def _build_context_block(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks into a numbered context block for the prompt."""
    if not chunks:
        return "No relevant documents found."

    lines: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        filename = meta.get("filename", "unknown")
        order_id = meta.get("order_id", "")
        page = meta.get("page_number", "")
        header = f"[{i}] {filename}" + (f" | Order: {order_id}" if order_id else "") + (f" | Page {page}" if page else "")
        lines.append(header)
        lines.append(chunk.get("text", "").strip())
        lines.append("")

    return "\n".join(lines)


def _build_history_block(history: list[Message], max_turns: int = 6) -> str:
    """Format the last N conversation turns as a chat transcript."""
    recent = history[-max_turns * 2:] if history else []
    if not recent:
        return ""
    lines = ["### Conversation History"]
    for msg in recent:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


async def generator(state: GraphState) -> GraphState:
    """
    Generate a response using the OpenAI GPT model.

    Builds a prompt with: system + chat history + retrieved context + user query.
    Includes source citations in the response.
    Handles LLM timeout gracefully — returns a user-facing error message.
    """
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, SystemMessage

    query: str = state.get("query", "")
    chunks: list[dict[str, Any]] = state.get("retrieved_chunks", [])
    history: list[Message] = state.get("chat_history", [])

    if not settings.openai_api_key:
        error_msg = "OPENAI_API_KEY is not configured. Please set it in your .env file."
        logger.error("[generator] %s", error_msg)
        return {**state, "response": error_msg, "sources": [], "error": error_msg}

    context_block = _build_context_block(chunks)
    history_block = _build_history_block(history)

    human_content = (
        (history_block + "\n\n" if history_block else "")
        + "### Retrieved Context\n"
        + context_block
        + "\n\n### User Question\n"
        + query
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        api_key=settings.openai_api_key,
        max_tokens=2048,
        timeout=30,
    )

    try:
        loop = asyncio.get_event_loop()
        ai_message = await loop.run_in_executor(
            None,
            lambda: llm.invoke(
                [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=human_content)]
            ),
        )
        response_text: str = ai_message.content  # type: ignore[assignment]
    except Exception as exc:
        error_msg = f"LLM request failed: {type(exc).__name__}: {exc}"
        logger.error("[generator] %s", error_msg)
        return {
            **state,
            "response": "I'm sorry, I encountered an error while generating a response. Please try again.",
            "sources": [],
            "error": error_msg,
        }

    # Extract cited source filenames
    sources: list[str] = []
    for chunk in chunks:
        fname = chunk.get("metadata", {}).get("filename")
        if fname and fname not in sources:
            sources.append(fname)

    logger.info("[generator] response_len=%d  sources=%d", len(response_text), len(sources))

    return {**state, "response": response_text, "sources": sources, "error": None}


async def generator_stream(state: GraphState) -> AsyncGenerator[str, None]:
    """
    Streaming variant of the generator node.

    Yields tokens one by one as they arrive from the LLM.
    Designed for WebSocket use in chat_router.py.

    Usage::
        async for token in generator_stream(state):
            await websocket.send_json({"type": "token", "data": token})
    """
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, SystemMessage

    query: str = state.get("query", "")
    chunks: list[dict[str, Any]] = state.get("retrieved_chunks", [])
    history: list[Message] = state.get("chat_history", [])

    if not settings.openai_api_key:
        yield "OPENAI_API_KEY is not configured."
        return

    context_block = _build_context_block(chunks)
    history_block = _build_history_block(history)

    human_content = (
        (history_block + "\n\n" if history_block else "")
        + "### Retrieved Context\n"
        + context_block
        + "\n\n### User Question\n"
        + query
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        api_key=settings.openai_api_key,
        max_tokens=2048,
        timeout=60,
        streaming=True,
    )

    try:
        async for chunk in llm.astream(
            [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=human_content)]
        ):
            token = chunk.content  # type: ignore[union-attr]
            if token:
                yield token
    except asyncio.TimeoutError:
        yield "\n\n[Error: LLM request timed out. Please try again.]"
    except Exception as exc:
        logger.error("[generator_stream] Error: %s", exc)
        yield f"\n\n[Error: {type(exc).__name__}]"


# ---------------------------------------------------------------------------
# Node 4 — memory
# ---------------------------------------------------------------------------

async def memory(state: GraphState) -> GraphState:
    """
    Persist the latest (query, response) turn to SQLite and update in-state history.

    Trims history to MAX_CHAT_HISTORY turns both in DB and in state.
    """
    from db.models import append_message, get_chat_history, trim_chat_history

    session_id: str = state.get("session_id", "default")
    query: str = state.get("query", "")
    response: str = state.get("response", "")
    sources: list[str] = state.get("sources", [])
    max_hist: int = settings.max_chat_history

    try:
        await append_message(session_id, "user", query, sources=[])
        await append_message(session_id, "assistant", response, sources=sources)
        await trim_chat_history(session_id, keep_last=max_hist)

        # Reload history from DB to get the authoritative trimmed state
        db_history = await get_chat_history(session_id, limit=max_hist)
        chat_history: list[Message] = [
            Message(role=m["role"], content=m["content"], sources=m.get("sources", []))
            for m in db_history
        ]
    except Exception as exc:
        logger.error("[memory] Failed to persist chat history: %s", exc)
        # Don't crash — return state without updated history
        chat_history = state.get("chat_history", [])

    logger.info(
        "[memory] session=%s  history_turns=%d", session_id, len(chat_history)
    )

    return {**state, "chat_history": chat_history}


# ---------------------------------------------------------------------------
# Node 5 — sql_aggregator (stub for v1)
# ---------------------------------------------------------------------------

async def sql_aggregator(state: GraphState) -> GraphState:
    """
    Handle aggregate queries (e.g. "total orders in March 2024").

    v1: Returns a helpful stub message. A full SQL implementation would
    query the job_files / ChromaDB metadata directly.
    """
    query: str = state.get("query", "")
    logger.info("[sql_aggregator] aggregate query: %r", query)

    # TODO v2: parse intent, run SQL aggregation over SQLite metadata table
    response = (
        "Aggregate queries (e.g. totals, counts, sums across orders) are not yet "
        "fully supported in this version. For now, try asking about specific orders "
        "by order ID or supplier name, and I'll retrieve those details for you."
    )

    return {
        **state,
        "response": response,
        "sources": [],
        "error": None,
    }
