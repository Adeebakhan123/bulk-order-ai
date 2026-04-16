"""
ingestion/pdf_parser.py — PDF text extraction with OCR fallback.

Pipeline per file
-----------------
1. Open PDF with PyMuPDF (fitz) — fast digital text extraction.
2. For each page: if extracted text < MIN_CHARS_PER_PAGE chars, mark as scanned.
3. For scanned pages: convert to PIL Image via pdf2image → run pytesseract OCR.
4. Parse order metadata from combined text using regex.
5. Build one llama_index Document per page (not per file) so chunk granularity
   is maximised and page-level citations are accurate.

All metadata extracted here flows through chunking → ChromaDB → LLM citations.
"""

from __future__ import annotations

import gc
import logging
import re
import sys
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

from llama_index.core import Document

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
MIN_CHARS_PER_PAGE: int = 50          # below this → treat page as scanned
OCR_DPI: int = 300                    # higher = more accurate but slower
MAX_OCR_WORKERS: int = 4              # parallel OCR threads per file

# ── Regex patterns for order metadata extraction ──────────────────────────────
_RE_ORDER_ID = re.compile(
    r"""
    (?:order\s*(?:\#|no\.?|number|id)\s*:?\s*)   # label variations
    ([A-Z0-9\-]{4,20})                           # capture group: the id
    """,
    re.IGNORECASE | re.VERBOSE,
)

_RE_DATE = re.compile(
    r"""
    (?:
        \b(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})\b   # DD/MM/YYYY or MM-DD-YY
      | \b(\d{4}[\/\-\.]\d{2}[\/\-\.]\d{2})\b          # YYYY-MM-DD
      | \b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*
          \s+\d{2,4})\b                                 # 12 March 2024
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

_RE_TOTAL = re.compile(
    r"""
    (?:total\s*(?:amount|due|payable|price)?\s*:?\s*)
    [\$£€₹]?\s*([\d,]+(?:\.\d{1,2})?)
    """,
    re.IGNORECASE | re.VERBOSE,
)

_RE_SUPPLIER = re.compile(
    r"(?:supplier|vendor|from|sold\s+by)\s*:?\s*([A-Za-z0-9 &.,'-]{3,60})",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_text_fitz(pdf_path: Path) -> list[tuple[int, str]]:
    """
    Open PDF with PyMuPDF and return [(page_num, text), ...] (1-indexed pages).

    Uses 'text' extraction mode which preserves reading order.
    Raises RuntimeError if the file cannot be opened.
    """
    try:
        doc = fitz.open(str(pdf_path))
    except Exception as exc:
        raise RuntimeError(f"PyMuPDF could not open {pdf_path.name}: {exc}") from exc

    pages: list[tuple[int, str]] = []
    try:
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text")  # type: ignore[call-arg]
            pages.append((page_num, text or ""))
    finally:
        doc.close()

    return pages


def _ocr_page(pdf_path: Path, page_num: int) -> str:
    """
    Render a single PDF page to an image and run pytesseract OCR on it.

    page_num is 1-indexed to match fitz convention.
    Returns extracted text string (may be empty if OCR finds nothing).
    """
    try:
        from pdf2image import convert_from_path
        import pytesseract
    except ImportError as exc:
        logger.error(
            "OCR dependencies missing (%s). Install pdf2image and pytesseract.", exc
        )
        return ""

    try:
        images = convert_from_path(
            str(pdf_path),
            dpi=OCR_DPI,
            first_page=page_num,
            last_page=page_num,
        )
        if not images:
            logger.warning("%s page %d: pdf2image returned no image", pdf_path.name, page_num)
            return ""

        text: str = pytesseract.image_to_string(images[0], lang="eng")
        images.clear()  # release PIL image memory
        return text
    except Exception as exc:
        logger.error(
            "OCR failed for %s page %d: %s", pdf_path.name, page_num, exc
        )
        return ""


def _extract_metadata(full_text: str, filename: str) -> dict[str, Any]:
    """
    Extract structured order metadata from the concatenated page text.

    Returns a dict with string/None values (None = not found).
    """
    # Order ID
    order_match = _RE_ORDER_ID.search(full_text)
    order_id: str | None = order_match.group(1).strip() if order_match else None

    # Date — take the first match
    date_match = _RE_DATE.search(full_text)
    date: str | None = None
    if date_match:
        # groups: (slash-date, iso-date, verbose-date) — pick whichever matched
        date = next((g for g in date_match.groups() if g), None)

    # Total amount
    total_match = _RE_TOTAL.search(full_text)
    total_amount: str | None = (
        total_match.group(1).replace(",", "").strip() if total_match else None
    )

    # Supplier
    supplier_match = _RE_SUPPLIER.search(full_text)
    supplier: str | None = (
        supplier_match.group(1).strip() if supplier_match else None
    )

    return {
        "filename": filename,
        "order_id": order_id,
        "date": date,
        "total_amount": total_amount,
        "supplier": supplier,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class PageExtractionResult:
    """Lightweight container for results of parsing a single PDF."""

    __slots__ = ("filename", "documents", "total_pages", "ocr_pages", "error")

    def __init__(
        self,
        filename: str,
        documents: list[Document],
        total_pages: int,
        ocr_pages: int,
        error: str | None = None,
    ) -> None:
        self.filename = filename
        self.documents = documents
        self.total_pages = total_pages
        self.ocr_pages = ocr_pages
        self.error = error


def parse_pdf(pdf_path: Path) -> PageExtractionResult:
    """
    Parse a single PDF file and return a PageExtractionResult.

    One llama_index.Document is produced per page.
    Scanned pages (text < MIN_CHARS_PER_PAGE chars) are automatically
    re-extracted with pytesseract OCR.

    This function is synchronous — call it in a thread pool from async code.

    Error handling
    --------------
    - Corrupted/unreadable PDF → returns result with error set, empty documents.
    - Page-level OCR failure   → skips that page, logs a warning.
    - Empty PDF (all pages OCR-empty) → returns result with warning, empty docs.
    """
    filename = pdf_path.name
    logger.info("Parsing %s", filename)

    # ── Step 1: Extract text with PyMuPDF ────────────────────────────────────
    try:
        raw_pages = _extract_text_fitz(pdf_path)
    except RuntimeError as exc:
        logger.error("Skipping %s: %s", filename, exc)
        return PageExtractionResult(
            filename=filename,
            documents=[],
            total_pages=0,
            ocr_pages=0,
            error=str(exc),
        )

    if not raw_pages:
        msg = f"{filename}: PDF has no pages"
        logger.warning(msg)
        return PageExtractionResult(
            filename=filename, documents=[], total_pages=0, ocr_pages=0, error=msg
        )

    # ── Step 2 & 3: OCR for scanned pages ────────────────────────────────────
    final_pages: list[tuple[int, str, bool]] = []  # (page_num, text, used_ocr)

    for page_num, text in raw_pages:
        if len(text.strip()) >= MIN_CHARS_PER_PAGE:
            final_pages.append((page_num, text, False))
        else:
            logger.info(
                "%s page %d: sparse text (%d chars), running OCR",
                filename, page_num, len(text.strip()),
            )
            ocr_text = _ocr_page(pdf_path, page_num)
            if ocr_text.strip():
                final_pages.append((page_num, ocr_text, True))
            else:
                logger.warning(
                    "%s page %d: OCR also returned empty text — skipping page",
                    filename, page_num,
                )

    ocr_page_count = sum(1 for _, _, used_ocr in final_pages if used_ocr)

    if not final_pages:
        msg = f"{filename}: no extractable text on any page (digital + OCR both empty)"
        logger.warning(msg)
        return PageExtractionResult(
            filename=filename,
            documents=[],
            total_pages=len(raw_pages),
            ocr_pages=ocr_page_count,
            error=msg,
        )

    # ── Step 4: Extract order-level metadata from full text ───────────────────
    full_text = "\n".join(text for _, text, _ in final_pages)
    order_meta = _extract_metadata(full_text, filename)

    # ── Step 5: Build one Document per page ──────────────────────────────────
    documents: list[Document] = []
    for page_num, text, used_ocr in final_pages:
        meta: dict[str, Any] = {
            **order_meta,
            "page_number": page_num,
            "total_pages": len(raw_pages),
            "extraction_method": "ocr" if used_ocr else "digital",
            # Unique doc_id so ChromaDB upsert is idempotent
            "doc_id": f"{filename}::page_{page_num}",
        }
        doc = Document(
            text=text,
            metadata=meta,
            doc_id=meta["doc_id"],
        )
        documents.append(doc)

    logger.info(
        "Parsed %s: %d pages, %d OCR, order_id=%s, total=%s",
        filename,
        len(final_pages),
        ocr_page_count,
        order_meta.get("order_id"),
        order_meta.get("total_amount"),
    )

    return PageExtractionResult(
        filename=filename,
        documents=documents,
        total_pages=len(raw_pages),
        ocr_pages=ocr_page_count,
    )


def parse_pdf_batch(pdf_paths: list[Path]) -> list[PageExtractionResult]:
    """
    Parse a list of PDF files sequentially, collecting gc after each one
    to keep memory stable for large batches (1000+ files).

    Returns a list of PageExtractionResult (one per input path).
    """
    results: list[PageExtractionResult] = []
    total = len(pdf_paths)

    for idx, path in enumerate(pdf_paths, start=1):
        logger.info("Batch progress: %d/%d — %s", idx, total, path.name)
        result = parse_pdf(path)
        results.append(result)

        # Free document text from memory after caller has consumed the result.
        # The caller is responsible for processing before the next iteration
        # if working with very large PDFs.
        gc.collect()

    return results


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pdf_parser.py <path/to/file.pdf> [file2.pdf ...]")
        sys.exit(1)

    logging.basicConfig(level=logging.DEBUG)

    for arg in sys.argv[1:]:
        p = Path(arg)
        if not p.exists():
            print(f"File not found: {p}")
            continue

        result = parse_pdf(p)

        if result.error:
            print(f"\n❌ {result.filename}: {result.error}")
        else:
            print(f"\n✓ {result.filename}")
            print(f"  Pages        : {result.total_pages}")
            print(f"  OCR pages    : {result.ocr_pages}")
            print(f"  Documents    : {len(result.documents)}")
            if result.documents:
                meta = result.documents[0].metadata
                print(f"  order_id     : {meta.get('order_id')}")
                print(f"  date         : {meta.get('date')}")
                print(f"  total_amount : {meta.get('total_amount')}")
                print(f"  supplier     : {meta.get('supplier')}")
                print(f"  First 200 chars of page 1:")
                print(f"  {result.documents[0].text[:200]!r}")
