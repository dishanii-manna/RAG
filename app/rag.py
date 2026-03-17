"""
RAG (Retrieval Augmented Generation): store PDF chunks, embed with Ollama, and answer questions.

Flow:
  On upload: add_chunks(doc_id, chunks) → for each chunk we get an embedding from Ollama,
  then store (chunk text + embedding) in ChromaDB under doc_id. One collection per document.
  On ask: answer_question(doc_id, question) → we embed the question, find the most similar chunks
  for that doc_id, then send those chunks + question to the LLM. The LLM answers using only that context.
"""
import os
from pathlib import Path
from typing import Optional

import chromadb
import ollama

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.environ.get("OLLAMA_LLM_MODEL", "tinyllama")

# Chroma requires a persist_directory; use a temp path (ephemeral in Docker /tmp).
CHROMA_DIR = Path(os.environ.get("CHROMA_PERSIST_DIR", "/tmp/rag_chroma"))
CHROMA_DIR.mkdir(parents=True, exist_ok=True)


def get_embedding(text: str) -> list[float]:
    """
    Flow: Converts a piece of text (a chunk or the user's question) into a vector of numbers (embedding).
    We use the same embedding model for both chunks and questions so we can compare them by similarity.
    Ollama runs the embedding model (e.g. nomic-embed-text) and returns the vector.
    """
    client = ollama.Client(host=OLLAMA_HOST)
    r = client.embeddings(model=EMBED_MODEL, prompt=text)
    return r["embedding"]


def get_client():
    """
    Flow: ChromaDB is our vector database. We use PersistentClient so data is saved to disk
    (CHROMA_DIR). Each document's chunks are stored in a separate "collection" so we can
    search only within the document the user asked about (via doc_id).
    """
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


# Global in-memory store: one collection per session/document for simplicity.
# Keyed by a simple doc_id (we'll use filename or "default").
_store: dict[str, chromadb.Collection] = {}
_chroma: Optional[chromadb.Client] = None


def _chroma_client() -> chromadb.Client:
    """
    Flow: We keep a single ChromaDB client for the app. This returns that client (creating it once).
    """
    global _chroma
    if _chroma is None:
        _chroma = get_client()
    return _chroma


def get_collection(doc_id: str = "default"):
    """
    Flow: Each uploaded document has its own ChromaDB "collection" (keyed by doc_id).
    When we add chunks or run a query, we need the collection for that document so we
    only search within the right PDF. This gets that collection (or creates it if first time).
    """
    client = _chroma_client()
    if doc_id not in _store:
        _store[doc_id] = client.get_or_create_collection(
            name=doc_id.replace("/", "_").replace(".", "_")[:63],
            metadata={"hnsw:space": "cosine"},
        )
    return _store[doc_id]


def add_chunks(doc_id: str, chunks: list[str]) -> None:
    """
    Flow: Called after PDF upload. For each text chunk we get an embedding from Ollama, then
    add (id, embedding, document text) to the ChromaDB collection for this doc_id. Later
    when the user asks a question, we'll search this collection for the most similar chunks.
    """
    if not chunks:
        return
    coll = get_collection(doc_id)
    embeddings = [get_embedding(c) for c in chunks]
    ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
    coll.add(ids=ids, embeddings=embeddings, documents=chunks)


def query(doc_id: str, question: str, top_k: int = 16) -> list[str]:
    """
    Flow: When the user asks a question we embed it, then ask ChromaDB: "in this document's
    collection (doc_id), which chunks are most similar to this question embedding?" We get
    back the top_k chunk texts. Those are the passages we'll send to the LLM as context.
    """
    coll = get_collection(doc_id)
    n = coll.count()
    if n == 0:
        return []
    q_embedding = get_embedding(question)
    results = coll.query(query_embeddings=[q_embedding], n_results=min(top_k, n))
    docs = results.get("documents", [[]])
    return docs[0] if docs else []


def answer_question(doc_id: str, question: str, top_k: int = 16) -> str:
    """
    Flow: Full RAG step for "Ask". We (1) retrieve the most relevant chunks for this doc_id
    and question (query), (2) build a prompt that says "answer using only this context",
    (3) send the prompt to the LLM (Ollama). The LLM returns an answer grounded in the
    document. We return that text to the API so the user sees it in the UI.
    """
    chunks = query(doc_id, question, top_k=top_k)
    context = "\n\n".join(chunks) if chunks else "(No relevant passages found.)"
    prompt = f"""You are a helpful assistant. Answer the user's question using ONLY the context below.

Rules:
- Answer directly as if explaining to the user. Do NOT use meta-phrases like "The context above provides...", "The answer is based on the provided context...", "Based on the document...", or "It highlights the process...". Just describe the topic itself (e.g. "The project is...", "It used...", "The timeframe was...").
- Stay on topic: if the user asks about one specific thing (e.g. a project, a person, a concept), include ONLY information that is clearly about that thing. Do NOT mix in details from other unrelated topics that appear in the context.
- Synthesize into a clear, polished answer. Do not dump or copy-paste the context. No filler at the start or end.
- Use short paragraphs or bullets where they help. If the answer is not in the context, say so in one sentence. Do not make up information.

Context:
{context}

Question: {question}

Answer:"""
    client = ollama.Client(host=OLLAMA_HOST)
    try:
        response = client.generate(model=LLM_MODEL, prompt=prompt)
        return response["response"].strip()
    except Exception as e:
        err = str(e)
        if "killed" in err.lower() or "signal" in err.lower():
            err += " (Often out-of-memory: try a smaller model like llama3.2 or give Docker more RAM.)"
        return f"Error calling LLM: {err}"
