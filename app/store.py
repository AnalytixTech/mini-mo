"""LanceDB vector store wrapper. Embedded, persists to data/lance.

Two logical kinds of records share one table, tagged by column 'kind':
  - 'source'   : raw chunks extracted from ingested documents (RAG corpus)
  - 'distilled': teacher-generated Q&A knowledge (Tier 0 distillation output)
"""
import uuid

import lancedb
import pyarrow as pa

from .config import settings, LANCE_DIR
from .embeddings import embed

TABLE = "knowledge"


def _schema(dim: int) -> pa.Schema:
    return pa.schema([
        pa.field("id", pa.string()),
        pa.field("text", pa.string()),
        pa.field("source", pa.string()),
        pa.field("kind", pa.string()),
        pa.field("question", pa.string()),
        pa.field("vector", pa.list_(pa.float32(), dim)),
    ])


class Store:
    def __init__(self):
        LANCE_DIR.mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(str(LANCE_DIR))
        self._table = (
            self._db.open_table(TABLE) if TABLE in self._db.table_names() else None
        )

    def _ensure(self, dim: int):
        if self._table is None:
            self._table = self._db.create_table(TABLE, schema=_schema(dim))

    def add(self, texts: list[str], metadatas: list[dict]) -> int:
        if not texts:
            return 0
        vectors = embed(texts)
        self._ensure(len(vectors[0]))
        rows = [
            {
                "id": str(uuid.uuid4()),
                "text": t,
                "source": m.get("source", ""),
                "kind": m.get("kind", ""),
                "question": m.get("question", ""),
                "vector": v,
            }
            for t, m, v in zip(texts, metadatas, vectors)
        ]
        self._table.add(rows)
        return len(rows)

    def query(self, text: str, k: int | None = None) -> list[dict]:
        k = k or settings.top_k
        if self._table is None or self._table.count_rows() == 0:
            return []
        qv = embed([text])[0]
        rows = (
            self._table.search(qv)
            .metric("cosine")
            .limit(min(k, self._table.count_rows()))
            .to_list()
        )
        return [
            {
                "text": r["text"],
                "meta": {"source": r["source"], "kind": r["kind"],
                         "question": r.get("question", "")},
                "distance": r.get("_distance"),
            }
            for r in rows
        ]

    def source_chunks(self, source: str) -> list[str]:
        """Return the raw 'source' chunk texts for a given document."""
        if self._table is None:
            return []
        tbl = self._table.to_arrow().to_pylist()
        return [r["text"] for r in tbl
                if r["source"] == source and r["kind"] == "source"]

    def stats(self) -> dict:
        if self._table is None:
            return {"total": 0, "by_kind": {}, "documents": []}
        rows = self._table.to_arrow().to_pylist()
        kinds: dict[str, int] = {}
        sources: set[str] = set()
        for r in rows:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
            if r["source"]:
                sources.add(r["source"])
        return {"total": len(rows), "by_kind": kinds, "documents": sorted(sources)}


_store: Store | None = None


def get_store() -> Store:
    global _store
    if _store is None:
        _store = Store()
    return _store
