"""Tier 0 distillation.

The teacher LLM reads the raw chunks of an ingested document and produces
clean, self-contained Q&A knowledge. Those pairs are embedded and written
back into the same vector store tagged kind='distilled', so future retrieval
surfaces higher-quality, pre-digested knowledge alongside the raw text.

This is knowledge distillation into the *database*, not into model weights
(that would be Tier 1 / fine-tuning). No GPU required.
"""
from .config import settings
from .store import get_store
from .llm import generate_json

DISTILL_SYSTEM = (
    "You are a knowledge-distillation engine. Given a passage, extract the key "
    "facts as self-contained question/answer pairs. Each answer must stand alone "
    "without needing the passage. Return STRICT JSON only."
)


def _prompt_for_chunk(text: str) -> str:
    n = settings.distill_questions_per_chunk
    return (
        f"Passage:\n\"\"\"\n{text}\n\"\"\"\n\n"
        f"Produce up to {n} high-value Q&A pairs capturing the most important, "
        f"factual, reusable knowledge in this passage. Skip filler. "
        f'Return a JSON array of objects: [{{"q": "...", "a": "..."}}].'
    )


def distill_source(source: str, progress=None) -> dict:
    """Distill every raw 'source' chunk belonging to `source` into Q&A knowledge.

    `progress` is an optional callable(done, total, message) for UI updates.
    """
    store = get_store()
    raw_chunks = store.source_chunks(source)
    if not raw_chunks:
        return {"source": source, "pairs_added": 0, "note": "no raw chunks found"}

    total = len(raw_chunks)
    pairs_texts: list[str] = []
    pairs_meta: list[dict] = []

    for i, doc in enumerate(raw_chunks, 1):
        if progress:
            progress(i - 1, total, f"distilling chunk {i}/{total}")
        try:
            pairs = generate_json(_prompt_for_chunk(doc), system=DISTILL_SYSTEM)
        except Exception as e:  # noqa: BLE001 - skip a bad chunk, keep going
            if progress:
                progress(i, total, f"chunk {i} failed: {e}")
            continue
        if not isinstance(pairs, list):
            continue
        for p in pairs:
            q = (p or {}).get("q", "").strip()
            a = (p or {}).get("a", "").strip()
            if q and a:
                pairs_texts.append(f"Q: {q}\nA: {a}")
                pairs_meta.append({"source": source, "kind": "distilled", "question": q})

    added = store.add(pairs_texts, pairs_meta) if pairs_texts else 0
    if progress:
        progress(total, total, f"done: {added} Q&A pairs added")
    return {"source": source, "chunks_processed": total, "pairs_added": added}
