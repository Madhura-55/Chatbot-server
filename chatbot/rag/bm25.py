"""BM25 keyword search: catches exact terms (\"COD\", \"₹499\", \"GST\") that embeddings blur."""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

STOPWORDS = set("""a an and are as at be by can do does for from how i if in is it its me my
of on or our so that the their them then there these this to was we what when where which
who why will with you your""".split())


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9₹]+", text.lower())
    out = []
    for w in words:
        if w in STOPWORDS:
            continue
        # Light stemming so "refunds" matches "refund" and "returned" matches "return".
        for suffix in ("ing", "ed", "es", "s"):
            if len(w) > len(suffix) + 3 and w.endswith(suffix):
                w = w[: -len(suffix)]
                break
        out.append(w)
    return out


class BM25Index:
    def __init__(self, texts: list[str]):
        self._tokens = [tokenize(t) for t in texts]
        self._bm25 = BM25Okapi(self._tokens) if texts else None

    def scores(self, query: str) -> np.ndarray:
        if self._bm25 is None:
            return np.zeros(0)
        return np.asarray(self._bm25.get_scores(tokenize(query)), dtype=np.float32)

    def top(self, query: str, n: int) -> list[tuple[int, float]]:
        s = self.scores(query)
        order = np.argsort(-s)[:n]
        return [(int(i), float(s[i])) for i in order if s[i] > 0]
