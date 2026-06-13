"""Document reading + chunking. Handles plain text and PDF."""
from pathlib import Path
import fitz  # PyMuPDF

from .config import settings


def extract_text(path: Path) -> str:
    """Return the full plain text of a .txt/.md or .pdf file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf(path)
    if suffix in {".txt", ".md", ".markdown", ".text"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {suffix}")


def _extract_pdf(path: Path) -> str:
    parts: list[str] = []
    with fitz.open(path) as doc:
        for page in doc:
            parts.append(page.get_text("text"))
    return "\n".join(parts)


def chunk_text(text: str,
               size: int | None = None,
               overlap: int | None = None) -> list[str]:
    """Split text into overlapping chunks, trying to break on paragraph
    boundaries so chunks stay semantically coherent."""
    size = size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap

    # Normalise whitespace but keep paragraph breaks.
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        # Try to end on a paragraph/sentence boundary within the window.
        if end < n:
            window = text[start:end]
            for sep in ("\n\n", "\n", ". ", " "):
                idx = window.rfind(sep)
                if idx > size * 0.5:  # only if it doesn't shrink the chunk too much
                    end = start + idx + len(sep)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks
