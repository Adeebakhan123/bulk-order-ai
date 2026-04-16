"""
graph/graph.py — Compile the LangGraph StateGraph.

Graph topology
--------------

                    ┌─────────────────────┐
                    │   query_understanding│
                    └──────────┬──────────┘
                               │
                   ┌───────────▼───────────┐
                   │  intent == "aggregate"?│
                   └──────┬────────────────┘
                          │ Yes             │ No
               ┌──────────▼──┐        ┌────▼──────┐
               │sql_aggregator│        │ retriever │
               └──────────┬──┘        └────┬──────┘
                          │                │
                          └──────┬─────────┘
                                 │
                          ┌──────▼──────┐
                          │  generator  │
                          └──────┬──────┘
                                 │
                          ┌──────▼──────┐
                          │   memory    │
                          └──────┬──────┘
                                 │
                                END

The graph is compiled once and reused for every request.
MemorySaver provides in-process state checkpointing keyed by session_id.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from graph.state import GraphState
from graph.nodes import (
    generator,
    memory,
    query_understanding,
    retriever,
    sql_aggregator,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Conditional edge — route after query_understanding
# ---------------------------------------------------------------------------

def _route_by_intent(state: GraphState) -> str:
    """
    Return the name of the next node based on detected intent.

    Called by LangGraph as a conditional edge function.
    """
    intent = state.get("intent", "lookup")
    error = state.get("error")

    if error:
        # Short-circuit to generator which will surface the error message
        logger.warning("[router] routing to generator due to error: %s", error)
        return "generator"

    if intent == "aggregate":
        return "sql_aggregator"

    # lookup / compare / unknown → normal RAG path
    return "retriever"


# ---------------------------------------------------------------------------
# Graph compilation (singleton)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_compiled_graph() -> Any:
    """
    Build, compile, and return the LangGraph StateGraph.

    The result is cached so compilation only happens once per process.
    Compilation is relatively expensive (builds a Pydantic schema for the
    state and validates all node/edge connections).

    Returns a CompiledGraph instance with an async `ainvoke` method.
    """
    # ── Build graph ────────────────────────────────────────────────────────────
    builder: StateGraph = StateGraph(GraphState)

    # Add nodes
    builder.add_node("query_understanding", query_understanding)
    builder.add_node("retriever", retriever)
    builder.add_node("generator", generator)
    builder.add_node("memory", memory)
    builder.add_node("sql_aggregator", sql_aggregator)

    # Entry point
    builder.set_entry_point("query_understanding")

    # Conditional routing after query_understanding
    builder.add_conditional_edges(
        "query_understanding",
        _route_by_intent,
        {
            "retriever": "retriever",
            "sql_aggregator": "sql_aggregator",
            "generator": "generator",   # error fast-path
        },
    )

    # Normal RAG path
    builder.add_edge("retriever", "generator")

    # Aggregate path joins back at generator (stub already sets response)
    builder.add_edge("sql_aggregator", "memory")

    # After generation always persist memory
    builder.add_edge("generator", "memory")

    # End
    builder.add_edge("memory", END)

    # ── Compile with in-memory checkpointer ───────────────────────────────────
    checkpointer = MemorySaver()
    compiled = builder.compile(checkpointer=checkpointer)

    logger.info("LangGraph StateGraph compiled successfully")
    return compiled


# ---------------------------------------------------------------------------
# Convenience async wrapper — used by chat_router
# ---------------------------------------------------------------------------

async def run_graph(
    query: str,
    session_id: str,
    filters: dict[str, Any] | None = None,
    chat_history: list[dict] | None = None,
) -> GraphState:
    """
    Run the full RAG graph for a single query and return the final state.

    Args:
        query      : User's natural-language question.
        session_id : Conversation session identifier (used as checkpoint key).
        filters    : Optional pre-set metadata filters (e.g. from UI).
        chat_history: Optional history to seed the first run of a new session.

    Returns:
        The final GraphState after all nodes have executed.
    """
    graph = get_compiled_graph()

    initial_state: GraphState = {
        "query": query,
        "session_id": session_id,
        "filters": filters or {},
        "chat_history": chat_history or [],
        "retrieved_chunks": [],
        "response": "",
        "sources": [],
        "intent": "",
        "rewritten_query": "",
        "error": None,
    }

    config = {"configurable": {"thread_id": session_id}}

    try:
        final_state: GraphState = await graph.ainvoke(initial_state, config=config)
    except Exception as exc:
        logger.error("[run_graph] Unhandled graph error for session %s: %s", session_id, exc)
        final_state = {
            **initial_state,
            "response": "An unexpected error occurred. Please try again.",
            "error": str(exc),
        }

    return final_state


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio
    import logging
    import os

    logging.basicConfig(level=logging.INFO)

    # Set a dummy API key so config validation passes
    os.environ.setdefault("OPENAI_API_KEY", "test-key-does-not-call-api")

    async def _test() -> None:
        graph = get_compiled_graph()
        print("Graph compiled ✓")
        print(f"  Nodes: {list(graph.nodes.keys()) if hasattr(graph, 'nodes') else 'N/A'}")

        # Run a lookup query (will fail at LLM call with dummy key, that's OK)
        print("\nRunning test query...")
        try:
            state = await run_graph(
                query="What is the total amount on order ORD-12345?",
                session_id="test-session-001",
            )
            print(f"  intent          : {state.get('intent')}")
            print(f"  rewritten_query : {state.get('rewritten_query')}")
            print(f"  filters         : {state.get('filters')}")
            print(f"  error           : {state.get('error')}")
            print(f"  response[:100]  : {state.get('response', '')[:100]}")
        except Exception as exc:
            print(f"  (expected error with dummy key): {exc}")

        print("\n✓ graph smoke test complete")

    asyncio.run(_test())
