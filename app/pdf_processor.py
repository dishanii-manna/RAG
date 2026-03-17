"""
Extract and chunk text from PDFs for general Q&A (works well with structured and multi-column docs).

Flow:
  Upload sends a PDF path → extract_text_from_pdf turns the PDF into one big text string →
  chunk_text splits that string into smaller pieces (chunks). Those chunks are what we
  embed and store in ChromaDB. When the user asks a question, we search for the chunks
  most similar to the question, so the chunking strategy matters for good retrieval.
"""
import re
from pathlib import Path

import fitz  # PyMuPDF


def extract_text_from_pdf(file_path: str | Path) -> str:
    """
    Flow: First step of processing an uploaded PDF. We open the file and read text from each
    page in "block" order (visual/reading order), which works better for multi-column layouts.
    The result is one string of all document text, with paragraphs separated by newlines.
    This string is then passed to chunk_text().
    """
    path = Path(file_path)
    if not path.suffix.lower() == ".pdf":
        raise ValueError("File must be a PDF")
    doc = fitz.open(path)
    text_parts = []
    for page in doc:
        # "blocks" keeps visual/reading order (helps with multi-column layouts)
        blocks = page.get_text("blocks")
        for b in blocks:
            if b[4].strip():
                text_parts.append(b[4].strip())
    doc.close()
    # Join with newlines to preserve paragraph/section boundaries
    return "\n\n".join(text_parts).strip()


def chunk_text(
    text: str,
    chunk_size: int = 320,
    overlap: int = 80,
) -> list[str]:
    """
    Flow: After we have the full PDF text, we split it into chunks. Each chunk is a short
    piece of text that we will embed and store in ChromaDB. When the user asks a question,
    we search for the chunks most similar to the question — so smaller, section-aware chunks
    help us retrieve the right part of the document. We use paragraph boundaries when possible
    and add overlap between chunks so we don't lose context at boundaries.
    """
    if not text or not text.strip():
        return []
    # Preserve paragraph breaks (double newline) for section-aware splitting
    paragraphs = re.split(r"\n\s*\n", text)
    chunks = []
    current = []
    current_len = 0

    for para in paragraphs:
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        # Split very long paragraphs into chunk_size pieces (with overlap) so we don't lose retrieval
        if len(para) > chunk_size:
            for i in range(0, len(para), chunk_size - overlap):
                piece = para[i : i + chunk_size].strip()
                if piece:
                    chunks.append(piece)
            continue
        # If adding this paragraph would exceed chunk_size, flush current first
        if current_len + len(para) + 2 > chunk_size and current:
            chunk = " ".join(current).strip()
            if chunk:
                chunks.append(chunk)
            overlap_text = chunk[-overlap:] if len(chunk) >= overlap else chunk
            current = [overlap_text] if overlap_text else []
            current_len = len(overlap_text)
        current.append(para)
        current_len += len(para) + 2

    if current:
        chunk = " ".join(current).strip()
        if chunk:
            chunks.append(chunk)
    return chunks
