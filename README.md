# PDF RAG Assistant

Ask natural-language questions about your PDF documents and get answers that are
**grounded in the source text** and returned with **page-level citations**.

Runs **fully local** on [Ollama](https://ollama.com) — no API keys, no data leaves your machine.

---

## What it does

Upload PDFs, ask questions, get answers backed by the documents:

```json
POST /ask   { "question": "How long is the return window?" }

{
  "answer": "You can return any item within 30 days of delivery for a full refund.",
  "sources": [{ "document": "handbook.pdf", "page": 1 }]
}
```

If the answer isn't in your documents, it says so instead of making one up.

## How it works (RAG pipeline)

```
PDF files ──▶ clean text ──▶ chunk (structure-aware) ──▶ embed ──▶ Chroma vector DB
                                                                       │
question ──▶ embed ──▶ similarity search ◀───────────────────────────┘
                              │
                     top-k relevant chunks ──▶ LLM (grounded prompt) ──▶ answer + citations
```

Key design choices:
- **Structure-aware chunking** — text is split under its headings and each chunk is
  tagged with its heading, so an isolated chunk still carries its context.
- **Grounded generation** — the model is instructed to answer *only* from retrieved
  context and to refuse when nothing relevant is found (reduces hallucination).
- **Citations** — every answer reports the source document and page.
- **Config via environment variables** — model names and paths are not hard-coded.

## Tech stack

FastAPI · Ollama (`nomic-embed-text` for embeddings, `llama3.2:3b` for generation) ·
ChromaDB (vector store) · pypdf.

## Setup

**1. Install Ollama and pull the models**
```bash
ollama pull nomic-embed-text
ollama pull llama3.2:3b
```
(Or run Ollama in Docker and expose port 11434.)

**2. Install Python dependencies**
```bash
pip install -r requirements.txt
```

**3. Add your PDFs**
Drop one or more `.pdf` files into the `data/` folder. A sample is included.

**4. Run the API**
```bash
uvicorn app.main:app --reload
```
Open the interactive docs at **http://localhost:8000/docs**.

## Usage

```bash
# health check (shows how many chunks are indexed)
curl http://localhost:8000/health

# ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How long does shipping take?"}'

# rebuild the index after adding new PDFs
curl -X POST http://localhost:8000/reindex
```

## Configuration

| Variable          | Default                      | Purpose                     |
|-------------------|------------------------------|-----------------------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1`  | Ollama OpenAI-compatible URL |
| `EMBED_MODEL`     | `nomic-embed-text`           | Embedding model             |
| `CHAT_MODEL`      | `llama3.2:3b`                | Generation model            |
| `DATA_DIR`        | `data`                       | Folder of source PDFs       |
| `DB_DIR`          | `chroma_db`                  | Vector DB location          |

## Known limitations / next steps

- **Tables** are flattened by text extraction; a table-aware extractor (e.g.
  `pdfplumber`) would handle them properly.
- **Scanned PDFs** need OCR before indexing.
- Swapping the models for a larger local model or a cloud API improves answer quality.
