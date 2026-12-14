"""Sentence embeddings for case narratives (used by the disposition model and duplicate detection)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from src.config import EMBED_MODEL


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


def embed(texts: list[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
    """Return L2-normalised float32 vectors, so a dot product equals cosine similarity."""
    vecs = get_model().encode(texts, batch_size=batch_size, show_progress_bar=show_progress,
                              normalize_embeddings=True, convert_to_numpy=True)
    return vecs.astype(np.float32)
