"""FastAPI app: ingest, ask, distill — with a minimal button UI."""
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from .config import DOCS_DIR
from .ingest import extract_text, chunk_text
from .store import get_store
from .rag import answer as rag_answer
from .distill import distill_source
from .jobs import registry
from .llm import health as llm_health

app = FastAPI(title="mini mo — local RAG + distillation")

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@app.get("/", response_class=HTMLResponse)
def index():
    return (WEB_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {"llm": llm_health(), "store": get_store().stats()}


@app.get("/stats")
def stats():
    return get_store().stats()


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    name = Path(file.filename or "upload").name
    dest = DOCS_DIR / name
    dest.write_bytes(await file.read())
    try:
        text = extract_text(dest)
    except ValueError as e:
        raise HTTPException(400, str(e))
    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(400, "No extractable text found in file.")
    metas = [{"source": name, "kind": "source", "chunk": i} for i in range(len(chunks))]
    added = get_store().add(chunks, metas)
    return {"source": name, "chunks_added": added, "chars": len(text)}


class AskBody(BaseModel):
    question: str


@app.post("/ask")
def ask(body: AskBody):
    if not body.question.strip():
        raise HTTPException(400, "Empty question.")
    return rag_answer(body.question)


class DistillBody(BaseModel):
    source: str


@app.post("/distill")
def distill(body: DistillBody):
    """The 'Distill' button: starts an async teacher->Q&A->DB job."""
    src = body.source
    job = registry.start("distill", lambda progress: distill_source(src, progress))
    return {"job_id": job.id}


@app.get("/job/{job_id}")
def job_status(job_id: str):
    job = registry.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job")
    return JSONResponse({
        "id": job.id, "kind": job.kind, "status": job.status,
        "done": job.done, "total": job.total, "message": job.message,
        "result": job.result, "error": job.error, "log": job.log[-10:],
    })
