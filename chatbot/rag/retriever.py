"""Hybrid search over the policy index: embeddings + BM25, fused, then reranked."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .bm25 import BM25Index
from .chunking import Chunk
from .index import IndexData
from .rerank import rerank

RRF_K = 60


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K,
                           weights: Optional[list[float]] = None) -> list[tuple[int, float]]:
    """Merge ranked lists of item ids. An item scores sum(weight / (k + rank))."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[int, float] = {}
    for w, ranking in zip(weights, rankings):
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + w / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: -kv[1])


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, data: IndexData, embedder, *, async_client=None, rerank_model: Optional[str] = None,
                 use_context: bool = True):
        self.data = data
        self.embedder = embedder
        self.async_client = async_client
        self.rerank_model = rerank_model
        texts = [c.indexed_text if use_context else f"{c.doc_title} > {c.heading}\n\n{c.text}"
                 for c in data.chunks]
        self.bm25 = BM25Index(texts)

    @property
    def size(self) -> int:
        return len(self.data.chunks)

    def vector_ranking(self, query: str, n: int) -> list[int]:
        if self.size == 0:
            return []
        q = self.embedder.embed_query(query)
        sims = self.data.vectors @ q
        return [int(i) for i in np.argsort(-sims)[:n]]

    def bm25_ranking(self, query: str, n: int) -> list[int]:
        return [i for i, _ in self.bm25.top(query, n)]

    def hybrid(self, query: str, n: int) -> list[tuple[int, float]]:
        return reciprocal_rank_fusion([self.vector_ranking(query, n), self.bm25_ranking(query, n)])[:n]

    async def search(self, query: str, k: int = 4, candidates: int = 20,
                     use_rerank: bool = True) -> list[Hit]:
        # Embedding the query is a blocking HTTP call for the Gemini embedder.
        fused = await asyncio.to_thread(self.hybrid, query, candidates)
        if not fused:
            return []
        pool = fused[: max(k * 3, 10)]
        if use_rerank and self.async_client is not None and self.rerank_model:
            order = await rerank(self.async_client, self.rerank_model, query,
                                 [self.data.chunks[i] for i, _ in pool], k)
            if order:
                return [Hit(self.data.chunks[pool[j][0]], pool[j][1]) for j in order]
        return [Hit(self.data.chunks[i], s) for i, s in fused[:k]]
