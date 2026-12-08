"""Measure policy retrieval quality on data/eval/questions.jsonl.

    python -m scripts.eval_retrieval            # uses the saved index (run scripts.ingest first)
    python -m scripts.eval_retrieval --k 4 --rerank

For each question we know which document section should be found. Reported per method:
  recall@k   share of questions whose expected section is in the top k results
  MRR        mean of 1/rank of the first correct result (0 if not in the top k)

Methods: vector only, BM25 only, hybrid (reciprocal rank fusion), and, with --rerank, hybrid +
reranking. Each is run on the chunks without and with their contextual-retrieval context, which
shows what contextual retrieval adds.
"""
import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

from chatbot.config import get_settings
from chatbot.rag.embeddings import make_embedder
from chatbot.rag.index import IndexData, load_index
from chatbot.rag.retriever import Retriever


def is_hit(chunk, item) -> bool:
    return chunk.doc_id == item["doc"] and item["heading"].lower() in chunk.heading.lower()


def score(rankings, chunks, items, k):
    recall, rr = 0, 0.0
    for ranking, item in zip(rankings, items):
        for rank, i in enumerate(ranking[:k]):
            if is_hit(chunks[i], item):
                recall += 1
                rr += 1 / (rank + 1)
                break
    n = len(items)
    return recall / n, rr / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--rerank", action="store_true", help="also score hybrid + rerank (uses the API)")
    ap.add_argument("--questions", default="data/eval/questions.jsonl")
    args = ap.parse_args()

    s = get_settings()
    data = load_index(s.index_dir)
    if data is None:
        raise SystemExit("No index found. Run: python -m scripts.ingest")
    items = [json.loads(line) for line in Path(args.questions).read_text().splitlines() if line.strip()]
    embedder = make_embedder(s)
    n = s.retrieval_candidates

    variants = {"with context": data}
    if any(c.context for c in data.chunks):
        plain = embedder.embed_documents([f"{c.doc_title} > {c.heading}\n\n{c.text}" for c in data.chunks])
        variants = {"without context": IndexData(data.chunks, np.asarray(plain), data.meta), **variants}

    client = None
    if args.rerank and s.anthropic_api_key:
        import anthropic
        client = anthropic.AsyncAnthropic(api_key=s.anthropic_api_key)

    print(f"{len(items)} questions, {len(data.chunks)} chunks, embedder {embedder.name}, k={args.k}\n")
    print(f"{'method':<28}{'recall@k':>10}{'MRR':>8}")
    for label, d in variants.items():
        r = Retriever(d, embedder, async_client=client, rerank_model=s.helper_model,
                      use_context=label == "with context")
        rows = {
            "vector": [r.vector_ranking(it["q"], n) for it in items],
            "bm25": [r.bm25_ranking(it["q"], n) for it in items],
            "hybrid": [[i for i, _ in r.hybrid(it["q"], n)] for it in items],
        }
        if client is not None:
            async def reranked():
                out = []
                for it in items:
                    hits = await r.search(it["q"], k=args.k, candidates=n, use_rerank=True)
                    out.append([d.chunks.index(h.chunk) for h in hits])
                return out
            rows["hybrid + rerank"] = asyncio.run(reranked())
        for name, rankings in rows.items():
            rec, mrr = score(rankings, d.chunks, items, args.k)
            print(f"{name + ' (' + label + ')':<28}{rec:>10.2f}{mrr:>8.2f}")


if __name__ == "__main__":
    main()
