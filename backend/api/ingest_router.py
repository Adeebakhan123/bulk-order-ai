"""
api/ingest_router.py — PDF ingestion endpoints.

Endpoints
---------
POST   /api/upload                  Accept up to 1000 PDFs, start background job
GET    /api/status/{job_id}         Poll ingestion progress
DELETE /api/documents/{filename}    Remove a file from ChromaDB + disk
"""

from __future__ import annotations

import asyncio
import gc
import logging
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse

from config import Settings, get_settings
from db.models import (
    add_job_files,
    create_job,
    get_job_status,
    set_job_status,
    update_job_file,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["ingestion"])

# Batch size for processing PDFs within a single job
_INGEST_BATCH_SIZE = 50


# ---------------------------------------------------------------------------
# Background ingestion pipeline
# ---------------------------------------------------------------------------

async def _run_ingestion_pipeline(
    job_id: str,
    pdf_paths: list[Path],
    settings: Settings,
) -> None:
    """
    Full async ingestion pipeline executed as a FastAPI BackgroundTask.

    Processes PDFs in batches of _INGEST_BATCH_SIZE to bound memory usage.
    After each batch, intermediate objects are released and gc.collect() is called.
    """
    from ingestion.pdf_parser import parse_pdf
    from ingestion.chunker import chunk_documents
    from ingestion.embedder import embed_nodes
    from vectorstore.chroma_store import get_vector_store

    await set_job_status(job_id, "processing")
    store = get_vector_store()
    loop = asyncio.get_event_loop()
    total = len(pdf_paths)

    logger.info("[job %s] Starting ingestion of %d PDFs", job_id, total)

    for batch_start in range(0, total, _INGEST_BATCH_SIZE):
        batch_paths = pdf_paths[batch_start : batch_start + _INGEST_BATCH_SIZE]
        logger.info(
            "[job %s] Batch %d–%d of %d",
            job_id, batch_start + 1, batch_start + len(batch_paths), total,
        )

        for pdf_path in batch_paths:
            filename = pdf_path.name
            await update_job_file(job_id, filename, status="processing")

            try:
                # Parse (CPU-bound) → run in thread pool to not block the event loop
                result = await loop.run_in_executor(None, parse_pdf, pdf_path)

                if result.error and not result.documents:
                    await update_job_file(
                        job_id, filename,
                        status="error",
                        error_msg=result.error,
                        pages=result.total_pages,
                        ocr_pages=result.ocr_pages,
                    )
                    continue

                # Chunk
                nodes = await loop.run_in_executor(
                    None, chunk_documents, result.documents
                )

                # Embed
                nodes = await loop.run_in_executor(
                    None, embed_nodes, nodes
                )

                # Upsert to vector store
                upsert_result = await loop.run_in_executor(
                    None, store.upsert_nodes, nodes
                )

                await update_job_file(
                    job_id, filename,
                    status="done",
                    pages=result.total_pages,
                    chunks=upsert_result.get("upserted", 0),
                    ocr_pages=result.ocr_pages,
                )

            except Exception as exc:
                logger.error("[job %s] Failed to process %s: %s", job_id, filename, exc)
                await update_job_file(
                    job_id, filename,
                    status="error",
                    error_msg=str(exc),
                )

        # Release batch memory
        del batch_paths
        gc.collect()

    # Mark job complete
    final_status = await get_job_status(job_id)
    if final_status:
        failed = final_status.get("failed", 0)
        processed = final_status.get("processed", 0)
        if failed == total:
            final = "error"
        elif failed > 0:
            final = "partial"
        else:
            final = "done"
    else:
        final = "done"

    await set_job_status(job_id, final)
    logger.info("[job %s] Ingestion complete — status=%s", job_id, final)


# ---------------------------------------------------------------------------
# POST /api/upload
# ---------------------------------------------------------------------------

@router.post("/upload")
async def upload_pdfs(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    settings: Settings = Depends(get_settings),
) -> JSONResponse:
    """
    Accept up to MAX_UPLOAD_FILES PDFs, save to disk, start background ingestion.

    Returns immediately with job_id — poll /api/status/{job_id} for progress.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    if len(files) > settings.max_upload_files:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files. Maximum is {settings.max_upload_files}, got {len(files)}.",
        )

    # Validate all files are PDFs
    non_pdfs = [f.filename for f in files if not (f.filename or "").lower().endswith(".pdf")]
    if non_pdfs:
        raise HTTPException(
            status_code=400,
            detail=f"Non-PDF files rejected: {non_pdfs[:5]}{'...' if len(non_pdfs) > 5 else ''}",
        )

    # Create job directory
    job_id = str(uuid.uuid4())
    job_dir = settings.upload_path / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # Save files to disk
    saved_paths: list[Path] = []
    filenames: list[str] = []
    save_errors: list[str] = []

    for upload in files:
        filename = Path(upload.filename or "unknown.pdf").name  # strip any path components
        dest = job_dir / filename
        try:
            content = await upload.read()
            dest.write_bytes(content)
            saved_paths.append(dest)
            filenames.append(filename)
        except Exception as exc:
            logger.error("Failed to save %s: %s", filename, exc)
            save_errors.append(filename)

    if not saved_paths:
        raise HTTPException(status_code=500, detail="Failed to save any uploaded files.")

    # Create DB records
    await create_job(job_id, job_dir, len(saved_paths))
    await add_job_files(job_id, filenames)

    # Kick off background ingestion
    background_tasks.add_task(
        _run_ingestion_pipeline, job_id, saved_paths, settings
    )

    logger.info("Job %s created — %d files queued for ingestion", job_id, len(saved_paths))

    return JSONResponse(
        status_code=202,
        content={
            "job_id": job_id,
            "file_count": len(saved_paths),
            "status": "processing",
            "save_errors": save_errors,
        },
    )


# ---------------------------------------------------------------------------
# GET /api/status/{job_id}
# ---------------------------------------------------------------------------

@router.get("/status/{job_id}")
async def get_job_status_endpoint(job_id: str) -> dict[str, Any]:
    """
    Return current ingestion job status.

    Response shape::
        {
          "job_id": "...",
          "total": 10,
          "processed": 7,
          "failed": 1,
          "status": "processing",   # pending | processing | done | partial | error
          "errors": [{"filename": "x.pdf", "error": "..."}]
        }
    """
    status = await get_job_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return status


# ---------------------------------------------------------------------------
# DELETE /api/documents/{filename}
# ---------------------------------------------------------------------------

@router.delete("/documents/{filename}")
async def delete_document(
    filename: str,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """
    Remove a document from ChromaDB and delete its files from disk.

    The filename is the original PDF filename (not the full path).
    """
    from vectorstore.chroma_store import get_vector_store

    store = get_vector_store()

    # 1. Remove from vector store
    loop = asyncio.get_event_loop()
    deleted_count = await loop.run_in_executor(
        None, store.delete_by_filename, filename
    )

    # 2. Remove file(s) from disk (may be in multiple job upload dirs)
    disk_deleted: list[str] = []
    try:
        for match in settings.upload_path.rglob(filename):
            match.unlink(missing_ok=True)
            disk_deleted.append(str(match))
    except Exception as exc:
        logger.warning("Error deleting %s from disk: %s", filename, exc)

    logger.info(
        "Deleted '%s' — vector chunks: %d, disk files: %d",
        filename, deleted_count, len(disk_deleted),
    )

    return {
        "filename": filename,
        "vector_chunks_deleted": deleted_count,
        "disk_files_deleted": len(disk_deleted),
    }
