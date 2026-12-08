"""Policy and help-centre search (the RAG pipeline as a tool)."""
from __future__ import annotations

from pydantic import BaseModel, Field

from .base import EVERYONE, Tool, ToolContext, ToolError


class SearchPoliciesArgs(BaseModel):
    query: str = Field(min_length=2, max_length=300, description=(
        "A focused search query, e.g. 'refund time for cash on delivery orders'. "
        "For a question with several parts, call this once per part."))


async def search_policies(ctx: ToolContext, a: SearchPoliciesArgs) -> dict:
    if ctx.retriever is None or ctx.retriever.size == 0:
        raise ToolError("The policy index is not built yet. Answer from general knowledge only if "
                        "you are sure, and suggest contacting support@deligo.live.")
    hits = await ctx.retriever.search(a.query, k=ctx.settings.retrieval_top_k,
                                      candidates=ctx.settings.retrieval_candidates,
                                      use_rerank=ctx.settings.rerank_enabled)
    passages = []
    for h in hits:
        c = h.chunk
        title = f"{c.doc_title} > {c.heading}" if c.heading else c.doc_title
        passages.append({"source": title, "text": c.text})
        ctx.add_source("policy", c.doc_id, c.doc_title)
    return {"query": a.query, "passages": passages}


TOOLS = [
    Tool(
        name="search_policies",
        description=(
            "Search Deligo's policies and help centre: returns, refunds, shipping and delivery, "
            "payments and COD, cancellations, warranty, accounts and privacy, terms, seller rules "
            "and commissions. Returns the most relevant passages with their source. Base policy "
            "answers only on these passages."
        ),
        args_model=SearchPoliciesArgs, handler=search_policies, roles=EVERYONE,
        status="Checking Deligo's policies",
    ),
]
