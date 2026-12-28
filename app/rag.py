"""
RAG core: load PDFs -> clean -> chunk -> embed -> store -> retrieve -> answer.
Uses a local Ollama server (OpenAI-compatible API) so it runs with no cloud keys.
All settings come from environment variables, with sensible defaults.
"""

import os
import re
import glob
from openai import OpenAI
from pypdf import PdfReader
import chromadb

# ---- configuration (override with env vars when deploying) ----
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
DATA_DIR = os.getenv("DATA_DIR", "data")
DB_DIR = os.getenv("DB_DIR", "chroma_db")

client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")  # key is ignored by Ollama
_chroma = chromadb.PersistentClient(path=DB_DIR)
_collection = _chroma.get_or_create_collection("documents")


def _embed(text: str):
    return client.embeddings.create(model=EMBED_MODEL, input=text).data[0].embedding


# ---- cleaning ----
def _clean(text: str):
    """Return clean lines: collapse whitespace, drop empty and page-number lines."""
    out = []
    for ln in text.splitlines():
        l = " ".join(ln.split())
        if not l:
            continue
        if re.fullmatch(r"page \d+( of \d+)?", l.lower()):
            continue
        out.append(l)
    return out


# ---- structure-aware chunking with heading context ----
def _is_heading(line: str) -> bool:
    l = line.strip()
    if not (3 <= len(l) <= 60) or l.endswith("."):
        return False
    letters = [c for c in l if c.isalpha()]
    mostly_caps = bool(letters) and sum(c.isupper() for c in letters) / len(letters) > 0.7
    return mostly_caps or bool(re.match(r"^\d+[.\)]", l))


def _split(text: str, size: int = 600, overlap: int = 100):
    out, start = [], 0
    while start < len(text):
        out.append(text[start:start + size])
        start += size - overlap
    return out


def _chunk(lines, source, page):
    """Group lines under their heading, then size-split. Heading is prepended
    to every chunk so an isolated chunk still carries its context."""
    sections, head, buf = [], "General", []
    for ln in lines:
        if _is_heading(ln):
            if buf:
                sections.append((head, " ".join(buf)))
            head, buf = ln, []
        else:
            buf.append(ln)
    if buf:
        sections.append((head, " ".join(buf)))

    out = []
    for head, text in sections:
        for piece in _split(text):
            out.append({
                "id": f"{source}-p{page}-{len(out)}",
                "text": f"{head}: {piece}",
                "source": source,
                "page": page,
            })
    return out


# ---- indexing ----
def count() -> int:
    return _collection.count()


def index_documents(force: bool = False):
    """Index every PDF in DATA_DIR. Skips work if already indexed, unless force=True."""
    global _collection
    if force:
        _chroma.delete_collection("documents")
        _collection = _chroma.get_or_create_collection("documents")
    if _collection.count() > 0:
        return {"indexed": False, "chunks": _collection.count(), "note": "already indexed"}

    chunks = []
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "*.pdf"))):
        source = os.path.basename(path)
        reader = PdfReader(path)
        for page_num, page in enumerate(reader.pages, start=1):
            chunks.extend(_chunk(_clean(page.extract_text() or ""), source, page_num))

    if not chunks:
        return {"indexed": False, "chunks": 0, "note": f"no PDFs found in {DATA_DIR}/"}

    _collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=[_embed(c["text"]) for c in chunks],
        metadatas=[{"source": c["source"], "page": c["page"]} for c in chunks],
    )
    return {"indexed": True, "chunks": _collection.count()}


# ---- ask ----
def ask(question: str, k: int = 3):
    res = _collection.query(query_embeddings=[_embed(question)], n_results=k)
    docs = res["documents"][0]
    metas = res["metadatas"][0]

    context = "\n\n".join(f"[{m['source']} p.{m['page']}] {d}" for d, m in zip(docs, metas))
    system = (
        "You are a helpful assistant answering questions about the user's documents. "
        "Use ONLY the context below; reason about meaning, not exact wording. "
        "If the context contains nothing relevant, reply exactly: "
        "I don't know based on the provided documents.\n\n"
        f"Context:\n{context}"
    )
    r = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": question}],
    )

    # de-duplicate sources (document + page)
    seen, sources = set(), []
    for m in metas:
        key = (m["source"], m["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"document": m["source"], "page": m["page"]})

    return {"answer": r.choices[0].message.content, "sources": sources}
