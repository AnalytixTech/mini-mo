"""Retrieval-augmented answering: retrieve chunks, then ground the LLM on them."""
from .store import get_store
from .llm import generate

SYSTEM = (
    "You are a precise assistant. Answer ONLY using the provided context. "
    "If the context does not contain the answer, say you don't know. "
    "Cite the source filename in brackets after facts when possible."
)


def answer(question: str) -> dict:
    hits = get_store().query(question)
    if not hits:
        return {
            "answer": "The knowledge base is empty. Ingest a document first.",
            "sources": [],
        }

    context_blocks = []
    for i, h in enumerate(hits, 1):
        src = h["meta"].get("source", "unknown")
        kind = h["meta"].get("kind", "source")
        context_blocks.append(f"[{i}] (source: {src}, kind: {kind})\n{h['text']}")
    context = "\n\n".join(context_blocks)

    prompt = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer using only the context above."
    )
    response = generate(prompt, system=SYSTEM)
    return {
        "answer": response,
        "sources": [
            {"source": h["meta"].get("source"), "kind": h["meta"].get("kind"),
             "preview": h["text"][:160]}
            for h in hits
        ],
    }
