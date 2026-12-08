"""Build, save and load the policy search index.

Files in INDEX_DIR:
  chunks.json   chunk text, heading, situating context, content hash
  vectors.npy   one normalized embedding per chunk (of chunk.indexed_text)
  meta.json     embedder name, build time, whether contexts were generated

Rebuilding reuses the context and the embedding of any chunk whose hash did not change, so
editing one policy only re-processes that policy's changed chunks.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger

from .chunking import Chunk, chunk_documents, load_documents
from .contextualize import contextualize_direct, contextualize_with_batches


@dataclass
class IndexData:
    chunks: list[Chunk]
    vectors: np.ndarray
    meta: dict


def load_index(index_dir: str | Path) -> Optional[IndexData]:
    d = Path(index_dir)
    if not (d / "chunks.json").exists() or not (d / "vectors.npy").exists():
        return None
    chunks = [Chunk.from_dict(c) for c in json.loads((d / "chunks.json").read_text(encoding="utf-8"))]
    vectors = np.load(d / "vectors.npy")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
    if len(chunks) != len(vectors):
        logger.error("Index is inconsistent ({} chunks, {} vectors); rebuild it", len(chunks), len(vectors))
        return None
    return IndexData(chunks, vectors, meta)


def save_index(index_dir: str | Path, data: IndexData) -> None:
    d = Path(index_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "chunks.json").write_text(json.dumps([c.to_dict() for c in data.chunks], ensure_ascii=False,
                                              indent=1), encoding="utf-8")
    np.save(d / "vectors.npy", data.vectors)
    (d / "meta.json").write_text(json.dumps(data.meta, indent=1), encoding="utf-8")


def build_index(settings, embedder, *, client=None,
                contextualize: bool = True, use_batches: Optional[bool] = None,
                force: bool = False) -> IndexData:
    """Chunk every policy, add context to new or changed chunks, embed, save."""
    docs = load_documents(settings.policies_dir)
    chunks = chunk_documents(docs, settings.chunk_max_tokens, settings.chunk_overlap_tokens)
    previous = None if force else load_index(settings.index_dir)
    same_embedder = previous is not None and previous.meta.get("embedder") == embedder.name
    old = {c.hash: (c, previous.vectors[i]) for i, c in enumerate(previous.chunks)} if previous else {}

    # 1. Contexts: reuse by hash, generate the rest.
    for c in chunks:
        if c.hash in old:
            c.context = old[c.hash][0].context
    missing = [c for c in chunks if not c.context]
    contextualized = False
    if contextualize and missing and client is not None:
        doc_map = {d.doc_id: d for d in docs}
        batches = settings.contextualize_with_batches if use_batches is None else use_batches
        logger.info("Generating context for {} chunks ({})", len(missing), "batch" if batches else "direct")
        if batches:
            contexts = contextualize_with_batches(client, settings.helper_model, doc_map, missing)
        else:
            contexts = contextualize_direct(client, settings.helper_model, doc_map, missing)
        for c in missing:
            c.context = contexts.get(c.id, "")
        contextualized = True
    elif contextualize and missing:
        logger.warning("No Anthropic key: indexing {} chunks without context", len(missing))

    # 2. Embeddings: reuse when the indexed text and the embedder are unchanged.
    vectors: list[Optional[np.ndarray]] = []
    to_embed: list[int] = []
    for i, c in enumerate(chunks):
        prev = old.get(c.hash)
        if same_embedder and prev and prev[0].context == c.context:
            vectors.append(prev[1])
        else:
            vectors.append(None)
            to_embed.append(i)
    if to_embed:
        logger.info("Embedding {} chunks with {}", len(to_embed), embedder.name)
        new = embedder.embed_documents([chunks[i].indexed_text for i in to_embed])
        for j, i in enumerate(to_embed):
            vectors[i] = new[j]
    matrix = np.stack(vectors).astype(np.float32) if vectors else np.zeros((0, 1), dtype=np.float32)

    data = IndexData(chunks, matrix, {
        "embedder": embedder.name,
        "built_at": int(time.time()),
        "documents": [d.doc_id for d in docs],
        "chunks": len(chunks),
        "with_context": sum(1 for c in chunks if c.context),
        "contextualized_now": contextualized,
    })
    save_index(settings.index_dir, data)
    logger.info("Index saved: {} chunks from {} documents", len(chunks), len(docs))
    return data
