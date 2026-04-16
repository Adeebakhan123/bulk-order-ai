"""
api/chat_router.py — Chat endpoints (REST + WebSocket).

Endpoints
---------
POST /api/chat              Non-streaming chat (single round-trip)
WS   /ws/chat/{session_id} Streaming chat via WebSocket
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from graph.graph import run_graph
from graph.nodes import generator_stream, query_understanding, retriever
from db.models import get_chat_history, get_or_create_session

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4096)
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    filters: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    response: str
    sources: list[str]
    session_id: str
    intent: str = ""
    error: str | None = None


# ---------------------------------------------------------------------------
# POST /api/chat  (non-streaming)
# ---------------------------------------------------------------------------

@router.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Run the full RAG pipeline and return the complete response in one shot.

    Suitable for clients that don't support WebSocket streaming.
    """
    await get_or_create_session(request.session_id)

    # Seed history from DB for existing sessions
    db_history = await get_chat_history(request.session_id)
    chat_history = [
        {"role": m["role"], "content": m["content"], "sources": m.get("sources", [])}
        for m in db_history
    ]

    final_state = await run_graph(
        query=request.query,
        session_id=request.session_id,
        filters=request.filters or {},
        chat_history=chat_history,
    )

    return ChatResponse(
        response=final_state.get("response", ""),
        sources=final_state.get("sources", []),
        session_id=request.session_id,
        intent=final_state.get("intent", ""),
        error=final_state.get("error"),
    )


# ---------------------------------------------------------------------------
# WebSocket /ws/chat/{session_id}  (streaming)
# ---------------------------------------------------------------------------

@router.websocket("/ws/chat/{session_id}")
async def ws_chat(websocket: WebSocket, session_id: str) -> None:
    """
    WebSocket streaming chat.

    Client sends:
        {"query": "...", "filters": {}}

    Server streams:
        {"type": "token",  "data": "..."}        — one per LLM token
        {"type": "done",   "sources": [...],
         "session_id": "...", "intent": "..."}   — when complete
        {"type": "error",  "message": "..."}     — on failure

    The graph's query_understanding and retriever nodes run first (not streamed),
    then generator_stream yields tokens live as they arrive from the LLM.
    """
    await websocket.accept()
    logger.info("WebSocket connected: session=%s", session_id)

    await get_or_create_session(session_id)

    try:
        while True:
            # ── Receive message ───────────────────────────────────────────────
            try:
                raw = await websocket.receive_text()
            except WebSocketDisconnect:
                logger.info("WebSocket disconnected cleanly: session=%s", session_id)
                break

            try:
                payload: dict[str, Any] = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "message": "Invalid JSON payload."})
                continue

            query: str = payload.get("query", "").strip()
            filters: dict[str, Any] = payload.get("filters", {})

            if not query:
                await websocket.send_json({"type": "error", "message": "Empty query."})
                continue

            # ── Build initial state ───────────────────────────────────────────
            db_history = await get_chat_history(session_id)
            chat_history = [
                {"role": m["role"], "content": m["content"], "sources": m.get("sources", [])}
                for m in db_history
            ]

            from graph.state import GraphState
            from config import get_settings

            state: GraphState = {
                "query": query,
                "session_id": session_id,
                "filters": filters,
                "chat_history": chat_history,
                "retrieved_chunks": [],
                "response": "",
                "sources": [],
                "intent": "",
                "rewritten_query": "",
                "error": None,
            }

            # ── Run query_understanding ───────────────────────────────────────
            try:
                state = await query_understanding(state)
            except Exception as exc:
                logger.error("query_understanding error: %s", exc)
                await websocket.send_json({"type": "error", "message": str(exc)})
                continue

            # Route aggregate queries through the full non-streaming graph
            if state.get("intent") == "aggregate":
                try:
                    final_state = await run_graph(
                        query=query,
                        session_id=session_id,
                        filters=filters,
                        chat_history=chat_history,
                    )
                    await websocket.send_json({
                        "type": "token",
                        "data": final_state.get("response", ""),
                    })
                    await websocket.send_json({
                        "type": "done",
                        "sources": final_state.get("sources", []),
                        "session_id": session_id,
                        "intent": final_state.get("intent", "aggregate"),
                    })
                except WebSocketDisconnect:
                    break
                except Exception as exc:
                    logger.error("Aggregate path error: %s", exc)
                    await _safe_send_error(websocket, str(exc))
                continue

            # ── Run retriever ────────────────────────────────────────────────
            try:
                state = await retriever(state)
            except Exception as exc:
                logger.error("retriever error: %s", exc)
                await _safe_send_error(websocket, str(exc))
                continue

            # ── Stream generator tokens ──────────────────────────────────────
            full_response_parts: list[str] = []
            try:
                async for token in generator_stream(state):
                    if token:
                        full_response_parts.append(token)
                        try:
                            await websocket.send_json({"type": "token", "data": token})
                        except WebSocketDisconnect:
                            logger.info("Client disconnected mid-stream: session=%s", session_id)
                            break
            except WebSocketDisconnect:
                logger.info("WebSocket disconnected during streaming: session=%s", session_id)
                break
            except Exception as exc:
                logger.error("Generator stream error: %s", exc)
                await _safe_send_error(websocket, f"Stream error: {exc}")
                continue

            # ── Persist to memory + send done ────────────────────────────────
            full_response = "".join(full_response_parts)
            sources: list[str] = list(
                {
                    chunk.get("metadata", {}).get("filename", "")
                    for chunk in state.get("retrieved_chunks", [])
                    if chunk.get("metadata", {}).get("filename")
                }
            )

            # Update state with response for memory node
            state["response"] = full_response
            state["sources"] = sources

            from graph.nodes import memory as memory_node
            try:
                await memory_node(state)
            except Exception as exc:
                logger.error("Memory node error: %s", exc)
                # Non-fatal — don't close the websocket

            try:
                await websocket.send_json({
                    "type": "done",
                    "sources": sources,
                    "session_id": session_id,
                    "intent": state.get("intent", "lookup"),
                })
            except WebSocketDisconnect:
                break

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: session=%s", session_id)
    except Exception as exc:
        logger.exception("Unexpected WebSocket error for session %s: %s", session_id, exc)
        await _safe_send_error(websocket, "Internal server error.")
    finally:
        logger.info("WebSocket handler exiting: session=%s", session_id)


async def _safe_send_error(websocket: WebSocket, message: str) -> None:
    """Send an error frame without raising if the socket is already closed."""
    try:
        await websocket.send_json({"type": "error", "message": message})
    except Exception:
        pass
