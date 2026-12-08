"""Text embeddings.

GeminiEmbedder is the default (the project already has a Gemini key). Any class with the
same two methods can replace it, e.g. a Voyage embedder. HashingEmbedder needs no API and is
used in tests or when no key is set; it only captures word overlap, so retrieval quality then
leans on BM25.
"""
from __future__ import annotations

import hashlib
import re
import time
from typing import Protocol

import numpy as np
from loguru import logger


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class GeminiEmbedder:
    def __init__(self, api_key: str, model: str = "gemini-embedding-001", batch_size: int = 50):
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=api_key)
        self._types = types
        self.model = model
        self.batch_size = batch_size
        self.name = f"gemini:{model}"

    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            for attempt in range(4):
                try:
                    result = self._client.models.embed_content(
                        model=self.model, contents=batch,
                        config=self._types.EmbedContentConfig(task_type=task_type),
                    )
                    vectors.extend(e.values for e in result.embeddings)
                    break
                except Exception as exc:  # noqa: BLE001 - rate limits are common on free keys
                    if attempt == 3:
                        raise
                    wait = 2 ** attempt * 2
                    logger.warning("Embedding batch failed ({}), retrying in {}s", exc, wait)
                    time.sleep(wait)
        return _normalize(np.asarray(vectors, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class HashingEmbedder:
    """Bag of words and word pairs hashed into a fixed-size vector."""

    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.name = f"hashing:{dim}"

    def _vec(self, text: str) -> np.ndarray:
        words = re.findall(r"[a-z0-9]+", text.lower())
        feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        v = np.zeros(self.dim, dtype=np.float32)
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.stack([self._vec(t) for t in texts])) if texts else np.zeros((0, self.dim))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._vec(text)[None, :])[0]


def make_embedder(settings) -> Embedder:
    if settings.gemini_api_key:
        return GeminiEmbedder(settings.gemini_api_key, settings.gemini_embedding_model)
    logger.warning("GEMINI_API_KEY not set: using the offline hashing embedder")
    return HashingEmbedder()
