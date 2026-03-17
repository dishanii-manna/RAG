"""
FastAPI app: PDF upload and Q&A over documents.

Flow:
  1. User opens /  → we serve the UI (index.html).
  2. User uploads PDF → POST /upload → we extract text, chunk it, store in ChromaDB under a doc_id → return doc_id.
  3. User asks a question → POST /ask (question + doc_id) → we retrieve relevant chunks, call LLM → return answer.
  The doc_id ties every question to the same uploaded document.
"""
import os
import re
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.pdf_processor import chunk_text, extract_text_from_pdf
from app.rag import add_chunks, answer_question

app = FastAPI(title="PDF RAG", description="Upload a PDF and ask questions (LLM runs locally in Docker)")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):
    """
    Flow: When any unhandled error happens (e.g. in /upload or /ask), we catch it here.
    We always return JSON { "detail": "..." } so the frontend can parse the error message
    instead of getting plain "Internal Server Error" text (which would break response.json()).
    """
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc)},
    )

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(exist_ok=True)


def safe_doc_id(filename: str) -> str:
    """
    Flow: Used during upload. We need a unique ID for this document so we can store its chunks
    in ChromaDB and later answer questions only from that document. We derive the ID from the
    filename (e.g. "My Report.pdf" → "My_Report") and sanitize it so it's safe for DB collection names.
    """
    base = Path(filename).stem
    return re.sub(r"[^a-zA-Z0-9_-]", "_", base)[:50] or "doc"


@app.get("/", response_class=HTMLResponse)
async def index():
    """
    Flow: First step — user opens the app in the browser. We serve the main page (index.html)
    which shows "Upload PDF" and (after upload) "Ask a question". This is the entry point.
    """
    html = STATIC_DIR / "index.html"
    if html.exists():
        return FileResponse(html)
    return _fallback_html()


def _fallback_html():
    """
    Flow: If index.html is missing, we return a minimal HTML page so the app still works
    (basic upload form). Normally we serve the real UI from app/static/index.html.
    """
    return HTMLResponse(
        """
        <!DOCTYPE html>
        <html>
        <head><meta charset="utf-8"><title>PDF RAG</title></head>
        <body>
        <h1>PDF RAG</h1>
        <p>Upload a PDF and ask questions. Add <code>app/static/index.html</code> for a custom UI.</p>
        <form action="/upload" method="post" enctype="multipart/form-data">
          <input type="file" name="file" accept=".pdf" required />
          <button type="submit">Upload PDF</button>
        </form>
        </body>
        </html>
        """
    )


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Flow: Step 2 — user has selected a PDF and clicked Upload. We:
      1. Save the file temporarily and extract raw text from the PDF.
      2. Split the text into chunks (so we can search by relevance later).
      3. Get a doc_id from the filename and store chunks + their embeddings in ChromaDB under that doc_id.
      4. Return doc_id and chunk count to the frontend. The frontend keeps doc_id and sends it with every question
         so answers come only from this document.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are allowed")
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp.flush()
            path = tmp.name
        try:
            text = extract_text_from_pdf(path)
        finally:
            os.unlink(path)
    except Exception as e:
        raise HTTPException(400, f"Failed to read PDF: {e}")
    if not text.strip():
        raise HTTPException(400, "PDF contains no extractable text")
    doc_id = safe_doc_id(file.filename)
    chunks = chunk_text(text)
    add_chunks(doc_id, chunks)
    return {"doc_id": doc_id, "filename": file.filename, "chunks": len(chunks)}


@app.post("/ask")
async def ask(
    question: str = Form(..., min_length=1),
    doc_id: str = Form("default"),
):
    """
    Flow: Step 3 — user has typed a question and clicked Ask. The frontend sends the question
    and the doc_id it got from the upload. We call the RAG engine: it finds the most relevant
    chunks from that document (via doc_id), builds a prompt with those chunks + the question,
    and asks the LLM to answer. We return the answer so the UI can display it.
    Same doc_id = same document, so all questions are about the PDF they uploaded.
    """
    answer = answer_question(doc_id, question)
    return {"question": question, "answer": answer, "doc_id": doc_id}


# Mount static files if directory exists and has content
if any(STATIC_DIR.iterdir()):
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
