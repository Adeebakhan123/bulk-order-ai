"""
main.py — FastAPI application entry point.

Startup sequence
----------------
1. Load settings (validates .env)
2. Initialise SQLite tables
3. Warm up ChromaDB persistent client
4. Mount API routers
5. Start uvicorn server
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse

from config import get_settings
from db.models import init_db
from api.ingest_router import router as ingest_router
from api.chat_router import router as chat_router

logger = logging.getLogger(__name__)
settings = get_settings()


# ---------------------------------------------------------------------------
# Lifespan: startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    AsyncContextManager used as FastAPI's lifespan handler.

    Everything before `yield` runs on startup.
    Everything after `yield` runs on shutdown.
    """
    logger.info("=== Bulk Order AI — starting up ===")

    # 1. Init SQLite schema
    await init_db()
    logger.info("SQLite ready at %s", settings.db_file)

    # 2. Warm up ChromaDB (creates persistent client, opens collection)
    from vectorstore.chroma_store import get_vector_store
    store = get_vector_store()
    logger.info("ChromaDB ready — %d documents indexed", store.count())

    # 3. Pre-compile LangGraph (avoids first-request latency)
    from graph.graph import get_compiled_graph
    get_compiled_graph()
    logger.info("LangGraph compiled and ready")

    logger.info("=== Startup complete — accepting requests ===")

    yield

    # ── Shutdown ──────────────────────────────────────────────────────────────
    logger.info("=== Bulk Order AI — shutting down ===")


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    app = FastAPI(
        title="Bulk Order Query System",
        description=(
            "AI-powered system for querying 1000+ order PDFs using RAG, "
            "LangGraph, ChromaDB, and Claude."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── CORS ──────────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Routers ───────────────────────────────────────────────────────────────
    app.include_router(ingest_router)
    app.include_router(chat_router)

    # ── Static file serving for uploaded PDFs ─────────────────────────────────
    uploads_path = settings.upload_path
    uploads_path.mkdir(parents=True, exist_ok=True)
    app.mount(
        "/uploads",
        StaticFiles(directory=str(uploads_path)),
        name="uploads",
    )

    # ── Health check ──────────────────────────────────────────────────────────
    @app.get("/health", tags=["system"])
    async def health() -> JSONResponse:
        """Quick liveness check used by Docker / load balancers."""
        from vectorstore.chroma_store import get_vector_store as _gvs
        store = _gvs()
        return JSONResponse(
            content={
                "status": "ok",
                "vector_store": store.health_check(),
                "version": "1.0.0",
            }
        )

    @app.get("/", tags=["system"])
    async def root() -> dict:
        return {
            "message": "Bulk Order AI is running",
            "docs": "/docs",
            "health": "/health",
        }

    return app


# ---------------------------------------------------------------------------
# Application instance (imported by uvicorn)
# ---------------------------------------------------------------------------

app = create_app()


# ---------------------------------------------------------------------------
# Direct run entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
