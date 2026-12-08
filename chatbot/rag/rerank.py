"""Rerank hybrid-search candidates with a small model."""
from __future__ import annotations

import re
from typing import Optional

from loguru import logger

from .chunking import Chunk

PROMPT = """You are ranking help-centre passages for a customer question.

<question>{query}</question>

<passages>
{passages}
</passages>

Return the numbers of the {k} passages most useful for answering the question, most useful
first, as a comma-separated list like "3, 0, 7". Leave out passages that are irrelevant.
Answer with the list only."""


async def rerank(async_client, model: str, query: str, candidates: list[Chunk], k: int) -> Optional[list[int]]:
    """Positions into `candidates`, best first, or None if reranking failed."""
    if len(candidates) <= 1:
        return list(range(len(candidates)))
    passages = "\n".join(
        f'<passage n="{i}" source="{c.doc_title}{" > " + c.heading if c.heading else ""}">\n'
        f"{c.text[:1200]}\n</passage>"
        for i, c in enumerate(candidates)
    )
    try:
        msg = await async_client.messages.create(
            model=model, max_tokens=1024, output_config={"effort": "low"},
            messages=[{"role": "user", "content": PROMPT.format(query=query, passages=passages, k=k)}],
        )
    except Exception as exc:  # noqa: BLE001 - fall back to fusion order
        logger.warning("Rerank failed: {}", exc)
        return None
    text = " ".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
    order: list[int] = []
    for n in re.findall(r"\d+", text):
        i = int(n)
        if 0 <= i < len(candidates) and i not in order:
            order.append(i)
    return order[:k] if order else None
