"""Seller listing helper (moved here from Deligo's /api/seller-assistant).

Two tasks, same request/response shape as before so the seller dashboard keeps working:
  generate-listing  {name, category?, features?, costPrice?} -> title, category, description,
                    suggestedPrice, pricingStrategy, keywords
  general-query     {query} -> {answer}
"""
from __future__ import annotations

import json
from typing import Any, Optional

from fastapi import HTTPException, status
from pydantic import BaseModel, Field, field_validator

from .config import Settings

LISTING_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "category": {"type": "string"},
        "description": {"type": "string"},
        "suggestedPrice": {"type": "number"},
        "pricingStrategy": {"type": "string"},
        "keywords": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "category", "description", "suggestedPrice", "pricingStrategy", "keywords"],
    "additionalProperties": False,
}

LISTING_SYSTEM = """You are an expert e-commerce copywriter, SEO specialist and pricing analyst for
Deligo, an Indian online marketplace. Write listings that are accurate to the seller's input:
never invent certifications, brand names or specifications the seller did not give."""

LISTING_PROMPT = """A seller wants to list a new product. Produce:
- title: an SEO-friendly product title (under 120 characters)
- category: the best Deligo category name, e.g. Electronics, Clothing, Home & Kitchen
- description: a persuasive, well-structured description using simple HTML (<p>, <ul>, <li>, <strong>)
- suggestedPrice: a competitive selling price in INR, a plain number
- pricingStrategy: the strategy name and a one or two sentence justification
- keywords: 5-10 search keywords

<product>
Name / idea: {name}
Category hint: {category}
Key features: {features}
Cost price: {cost}
</product>"""

QUERY_SYSTEM = """You are Deligo's seller assistant. Answer the seller's question about selling on an
Indian online marketplace accurately, practically and concisely. If it depends on Deligo-specific
rules you don't know, say so and point them to seller support."""


class SellerAssistantRequest(BaseModel):
    task: str
    payload: dict[str, Any] = Field(default_factory=dict)


class ListingPayload(BaseModel):
    name: str = Field(min_length=1, max_length=300)
    category: Optional[str] = Field(default=None, max_length=100)
    features: Optional[str] = Field(default=None, max_length=3000)
    costPrice: Optional[float] = Field(default=None, ge=0)

    @field_validator("category", "features", "costPrice", mode="before")
    @classmethod
    def _blank_is_none(cls, v):
        return None if isinstance(v, str) and not v.strip() else v


class QueryPayload(BaseModel):
    query: str = Field(min_length=1, max_length=3000)


def _text(message: Any) -> str:
    return "".join(b.text for b in message.content if getattr(b, "type", None) == "text").strip()


async def generate_listing(client: Any, settings: Settings, p: ListingPayload) -> dict:
    prompt = LISTING_PROMPT.format(
        name=p.name, category=p.category or "Unknown", features=p.features or "None provided",
        cost=f"₹{p.costPrice:g}" if p.costPrice is not None else "Unknown")
    msg = await client.messages.create(
        model=settings.chat_model, max_tokens=8000, system=LISTING_SYSTEM,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": LISTING_SCHEMA}},
        messages=[{"role": "user", "content": prompt}],
    )
    if msg.stop_reason == "refusal":
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "This product can't be listed.")
    try:
        return json.loads(_text(msg))
    except json.JSONDecodeError:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Failed to generate a valid listing.")


async def answer_query(client: Any, settings: Settings, p: QueryPayload) -> dict:
    msg = await client.messages.create(
        model=settings.chat_model, max_tokens=4000, system=QUERY_SYSTEM,
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": p.query}],
    )
    return {"answer": _text(msg)}
