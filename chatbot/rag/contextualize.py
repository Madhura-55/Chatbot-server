"""Contextual retrieval: give each chunk a short description of where it sits in its document.

A chunk like "Refunds are processed within 5-7 business days" does not say *which* refunds.
Before indexing, a small model reads the whole document plus the chunk and writes one or two
sentences of context ("This section of Deligo's Return & Refund Policy covers ..."). The
context is prepended to the chunk for both embeddings and BM25.

The whole document goes in a cached prompt block, so every chunk of the same document
re-reads it from the cache. With `use_batches`, all requests go through the Message Batches
API (half price, asynchronous); otherwise they run as concurrent regular requests.
"""
from __future__ import annotations

import time
from typing import Optional

from loguru import logger

from .chunking import Chunk, Document

PROMPT_DOC = "<document>\n{doc}\n</document>"
PROMPT_CHUNK = (
    "Here is the chunk we want to situate within the whole document\n"
    "<chunk>\n{chunk}\n</chunk>\n"
    "Please give a short succinct context to situate this chunk within the overall document "
    "for the purposes of improving search retrieval of the chunk. Mention the document name. "
    "Answer only with the succinct context and nothing else."
)


def _params(model: str, doc: Document, chunk: Chunk) -> dict:
    return {
        "model": model,
        "max_tokens": 1024,
        "output_config": {"effort": "low"},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT_DOC.format(doc=doc.text),
                 "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": PROMPT_CHUNK.format(chunk=chunk.text)},
            ],
        }],
    }


def _text(message) -> str:
    return " ".join(b.text for b in message.content if getattr(b, "type", None) == "text").strip()


def contextualize_with_batches(client, model: str, docs: dict[str, Document],
                               chunks: list[Chunk], poll_seconds: int = 20,
                               timeout_seconds: int = 3 * 3600) -> dict[str, str]:
    """Synchronous: submit one Message Batch and wait for it. Returns {chunk_id: context}."""
    if not chunks:
        return {}
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    by_custom_id = {f"c{i}": c for i, c in enumerate(chunks)}
    batch = client.messages.batches.create(requests=[
        Request(custom_id=cid, params=MessageCreateParamsNonStreaming(**_params(model, docs[c.doc_id], c)))
        for cid, c in by_custom_id.items()
    ])
    logger.info("Submitted contextual-retrieval batch {} ({} chunks)", batch.id, len(chunks))
    started = time.monotonic()
    while True:
        batch = client.messages.batches.retrieve(batch.id)
        if batch.processing_status == "ended":
            break
        if time.monotonic() - started > timeout_seconds:
            raise TimeoutError(f"Batch {batch.id} did not finish in time")
        logger.info("Batch {}: {} processing", batch.id, batch.request_counts.processing)
        time.sleep(poll_seconds)

    out: dict[str, str] = {}
    for result in client.messages.batches.results(batch.id):
        chunk = by_custom_id.get(result.custom_id)
        if chunk is None:
            continue
        if result.result.type == "succeeded":
            out[chunk.id] = _text(result.result.message)
        else:
            logger.warning("Context for {} failed: {}", chunk.id, result.result.type)
    return out


def contextualize_direct(client, model: str, docs: dict[str, Document],
                         chunks: list[Chunk], concurrency: int = 4) -> dict[str, str]:
    """Synchronous, without batches: a few regular requests in parallel threads."""
    from concurrent.futures import ThreadPoolExecutor

    def one(c: Chunk) -> tuple[str, Optional[str]]:
        try:
            return c.id, _text(client.messages.create(**_params(model, docs[c.doc_id], c)))
        except Exception as exc:  # noqa: BLE001 - a missing context only lowers recall
            logger.warning("Context for {} failed: {}", c.id, exc)
            return c.id, None

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(one, chunks))
    return {cid: ctx for cid, ctx in results if ctx}
