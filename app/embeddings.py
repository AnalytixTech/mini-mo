"""Local embedding model. Lazy-loaded so app startup stays fast."""
from functools import lru_cache

from .config import settings


@lru_cache(maxsize=1)
def _model():
    # Imported lazily: sentence-transformers pulls in torch, which is heavy.
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.embed_model)


def embed(texts: list[str]) -> list[list[float]]:
    """Return one embedding vector per input string."""
    if not texts:
        return []
    vecs = _model().encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return [v.tolist() for v in vecs]
