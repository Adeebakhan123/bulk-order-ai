# 📦 Bulk Order AI

> AI-powered system to query 1,000+ order PDFs using natural language.
> Built with **FastAPI · LangGraph · LlamaIndex · ChromaDB · OpenAI · React**.

---

## Architecture

```
User uploads PDFs
      ↓
FastAPI ingest_router → LlamaIndex PDF Parser (PyMuPDF + OCR fallback)
      ↓
SentenceWindowNodeParser (chunker) → HuggingFace Embedder
      ↓
ChromaDB PersistentClient  ←→  (optional Pinecone)
      ↓
LangGraph RAG Pipeline:
  query_understanding → retriever (BM25 + semantic + RRF) → generator (OpenAI GPT) → memory
      ↓
FastAPI chat_router → WebSocket streaming → React frontend
```

---

## Folder Structure

```
bulk-order-ai/
├── backend/
│   ├── main.py                  FastAPI entry point
│   ├── config.py                Env + pydantic settings
│   ├── requirements.txt
│   ├── .env                     ← copy from .env.example
│   ├── ingestion/
│   │   ├── pdf_parser.py        LlamaIndex + PyMuPDF + OCR fallback
│   │   ├── chunker.py           SentenceWindow + table-aware chunking
│   │   └── embedder.py          HuggingFace sentence-transformers wrapper
│   ├── vectorstore/
│   │   ├── chroma_store.py      ChromaDB (local persistent)
│   │   └── pinecone_store.py    Pinecone adapter (same interface)
│   ├── graph/
│   │   ├── state.py             LangGraph TypedDict state schema
│   │   ├── nodes.py             4 graph nodes + streaming generator
│   │   └── graph.py             Compiled StateGraph with MemorySaver
│   ├── api/
│   │   ├── ingest_router.py     POST /api/upload, GET /api/status/{job_id}
│   │   └── chat_router.py       POST /api/chat, WS /ws/chat/{session_id}
│   └── db/
│       └── models.py            SQLite schema (jobs, sessions, messages)
└── frontend/
    ├── index.html
    ├── vite.config.js           Proxy: /api + /ws → backend:8000
    ├── tailwind.config.js
    └── src/
        ├── App.jsx
        ├── index.css            Dark-mode design system
        ├── components/
        │   ├── UploadPanel.jsx  Drag-drop, progress bars, status
        │   ├── ChatWindow.jsx   WebSocket chat, streaming, example prompts
        │   ├── MessageBubble.jsx User/AI bubbles, markdown, citations
        │   └── StatusBadge.jsx  Animated status indicator
        └── hooks/
            ├── useUpload.js     Multipart upload + polling
            └── useChat.js       WebSocket lifecycle + reconnect
```

---

## Prerequisites

| Tool | Version |
|---|---|
| Python | 3.11+ |
| Node.js | 18+ |
| Tesseract OCR | 5.x (for scanned PDF fallback) |
| Poppler | latest (for pdf2image) |

### Install Tesseract (Windows)

Download the installer from [UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) and add it to `PATH`.

### Install Poppler (Windows)

Download from [oschwartz10612/poppler-windows](https://github.com/oschwartz10612/poppler-windows/releases) and add `bin/` to `PATH`.

---

## Quick Start

### 1 — Backend

```bash
cd bulk-order-ai/backend

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Configure environment
copy .env.example .env          # Windows
# cp .env.example .env          # macOS/Linux
# Edit .env — set OPENAI_API_KEY at minimum

# Start the server
python main.py
# → Running at http://localhost:8000
# → API docs at http://localhost:8000/docs
```

### 2 — Frontend

```bash
cd bulk-order-ai/frontend

npm install
npm run dev
# → Running at http://localhost:5173
```

Open **http://localhost:5173** in your browser.

---

## Configuration Reference (backend/.env)

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | OpenAI API key |
| `VECTOR_BACKEND` | `chroma` | `chroma` or `pinecone` |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | HuggingFace model name or `openai` |
| `UPLOAD_DIR` | `./uploads` | Where uploaded PDFs are saved |
| `CHROMA_DIR` | `./chroma_db` | ChromaDB persistence directory |
| `DB_PATH` | `./orders.db` | SQLite database path |
| `MAX_UPLOAD_FILES` | `1000` | Max files per upload batch |
| `CHUNK_SIZE` | `512` | Token chunk size |
| `CHUNK_OVERLAP` | `64` | Token overlap between chunks |
| `TOP_K_RETRIEVAL` | `8` | Chunks returned per query |
| `MAX_CHAT_HISTORY` | `20` | Turns kept in memory |

---

## API Reference

### Ingest

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/upload` | Upload 1–1000 PDF files (multipart/form-data, field: `files`) |
| `GET` | `/api/status/{job_id}` | Poll processing status |
| `DELETE` | `/api/documents/{filename}` | Remove a document from the index |

#### Example — Upload

```bash
curl -X POST http://localhost:8000/api/upload \
  -F "files=@invoice001.pdf" \
  -F "files=@invoice002.pdf"
```

```json
{
  "job_id": "abc123",
  "file_count": 2,
  "status": "processing"
}
```

#### Example — Status

```bash
curl http://localhost:8000/api/status/abc123
```

```json
{
  "job_id": "abc123",
  "total": 2,
  "processed": 2,
  "failed": 0,
  "status": "done",
  "errors": []
}
```

### Chat

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/chat` | Non-streaming single round-trip |
| `WebSocket` | `/ws/chat/{session_id}` | Streaming token-by-token |

#### Example — REST Chat

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the total on order ORD-10042?", "session_id": "my-session"}'
```

#### WebSocket Protocol

**Client sends:**
```json
{ "query": "List all orders from March 2024", "filters": {} }
```

**Server streams:**
```json
{ "type": "token", "data": "Here " }
{ "type": "token", "data": "are " }
{ "type": "done",  "sources": ["invoice_march.pdf"], "session_id": "..." }
```

---

## How the RAG Pipeline Works

```
1. query_understanding
   ├── Intent: lookup / aggregate / compare / unknown
   ├── Regex extraction: order_id, date range, supplier name
   └── Query rewriting: normalise vague pronouns

2. retriever (hybrid)
   ├── Semantic: ChromaDB cosine similarity (top 16)
   ├── Keyword: BM25Okapi on full corpus (top 16)
   └── Merge: Reciprocal Rank Fusion → top 8 chunks

3. generator
   ├── Prompt: system + history (last 6 turns) + context + query
   ├── LLM: OpenAI GPT-4o-mini (streaming)
   └── Citations: [Source: filename.pdf] extracted automatically

4. memory
   ├── Persist (query, response) to SQLite
   └── Trim history to MAX_CHAT_HISTORY turns
```

---

## Handling Scanned PDFs

The system automatically detects scanned PDFs:
- If extracted text < 50 chars/page → triggers OCR fallback
- OCR uses **pdf2image** (Poppler) + **pytesseract** (Tesseract 5)
- Both regular and OCR-processed pages carry the same metadata

---

## Performance Notes

- **Batch processing**: 1000 PDFs processed in batches of 50 with `gc.collect()` between batches
- **Embedding**: 64 chunks embedded at a time (HuggingFace local model)
- **ChromaDB**: upserts in batches of ≤ 100 to avoid memory spikes
- **Streaming**: tokens yielded via async generator — no blocking

---

## Development

```bash
# Run backend with hot-reload
cd backend
uvicorn main:app --reload --port 8000

# Run frontend dev server
cd frontend
npm run dev

# Lint frontend
npm run lint
```

### Standalone module tests

```bash
cd backend

# Test config loading
python config.py

# Test graph compilation
python -m graph.graph

# Test ChromaDB connection
python -m vectorstore.chroma_store
```

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `OPENAI_API_KEY not configured` | Add your key to `backend/.env` |
| Tesseract not found | Install Tesseract 5 and add to PATH |
| `pdf2image` errors | Install Poppler and add `bin/` to PATH |
| ChromaDB `sqlite3` version error | Upgrade Python to 3.11+ or install `pysqlite3-binary` |
| `pydantic_settings` not found | Run `pip install pydantic-settings` |
| WebSocket disconnect in browser | Check backend is running on port 8000 |
| Uploads folder not created | Backend creates it automatically on startup |

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | OpenAI GPT-4o-mini |
| Orchestration | LangGraph 0.1+ with MemorySaver |
| RAG framework | LlamaIndex 0.10+ |
| Embeddings | sentence-transformers all-MiniLM-L6-v2 |
| Vector DB | ChromaDB 0.5+ (persistent) / Pinecone (optional) |
| PDF parsing | PyMuPDF + pytesseract + pdf2image |
| Hybrid search | BM25Okapi + cosine with Reciprocal Rank Fusion |
| Backend | FastAPI 0.111 + uvicorn |
| Database | SQLite via aiosqlite |
| Frontend | React 18 + Vite + Tailwind CSS 3 |
| HTTP client | axios |
| Realtime | WebSocket (native browser API) |

---

*Built with ❤️ using Python 3.11 + React 18*
