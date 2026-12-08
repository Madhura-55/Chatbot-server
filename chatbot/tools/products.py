"""Product catalogue tools (public data: any role)."""
from __future__ import annotations

import re
from typing import Optional

from bson import ObjectId
from bson.errors import InvalidId
from loguru import logger
from pydantic import BaseModel, Field

from .base import EVERYONE, Tool, ToolContext, ToolError


def _final_price(price: float, discount: float) -> float:
    if not discount:
        return round(price, 2)
    return round(price * (1 - discount / 100), 2)


def _shape(p: dict) -> dict:
    price = float(p.get("price") or 0)
    discount = float(p.get("discount") or 0)
    stock = int(p.get("stock") or 0) - int(p.get("reserved") or 0)
    return {
        "product_id": str(p.get("_id") or p.get("id")),
        "name": p.get("name"),
        "price_inr": _final_price(price, discount),
        "mrp_inr": round(price, 2),
        "discount_percent": discount,
        "in_stock": stock > 0,
        "stock": max(stock, 0),
        "category": p.get("category_name"),
        "seller": p.get("seller_name"),
        "rating": p.get("rating"),
    }


class SearchProductsArgs(BaseModel):
    query: str = Field(min_length=1, max_length=200,
                       description="What the user is looking for, e.g. 'wireless earphones'.")
    max_price: Optional[float] = Field(default=None, ge=0, description="Upper price limit in INR.")
    min_price: Optional[float] = Field(default=None, ge=0, description="Lower price limit in INR.")
    in_stock_only: bool = Field(default=False, description="Only products currently in stock.")
    limit: int = Field(default=5, ge=1, le=10)


async def _search_via_search_server(ctx: ToolContext, a: SearchProductsArgs) -> Optional[list[dict]]:
    params = {"query": a.query, "limit": a.limit}
    if a.max_price is not None:
        params["max_price"] = a.max_price
    if a.min_price is not None:
        params["min_price"] = a.min_price
    if a.in_stock_only:
        params["in_stock"] = "true"
    try:
        r = await ctx.http.get(f"{ctx.settings.search_server_url.rstrip('/')}/search",
                               params=params, timeout=4.0)
        r.raise_for_status()
    except Exception as exc:  # noqa: BLE001 - fall back to MongoDB
        logger.info("Search server unavailable ({}), using MongoDB", type(exc).__name__)
        return None
    items = []
    for p in r.json().get("products", []):
        items.append({
            "product_id": p.get("id"),
            "name": p.get("name"),
            "price_inr": p.get("discounted_price") or _final_price(p.get("price", 0), p.get("discount", 0)),
            "mrp_inr": p.get("price"),
            "discount_percent": p.get("discount", 0),
            "in_stock": p.get("in_stock", (p.get("stock") or 0) > 0),
            "stock": p.get("stock"),
            "category": p.get("category_name"),
            "seller": p.get("seller_name"),
            "rating": p.get("rating"),
        })
    return items


async def _search_via_mongo(ctx: ToolContext, a: SearchProductsArgs) -> list[dict]:
    words = [w for w in re.findall(r"[\w]+", a.query) if len(w) > 1][:6]
    if not words:
        return []
    pattern = "|".join(re.escape(w) for w in words)
    query: dict = {
        "status": "active",
        "$or": [{"name": {"$regex": pattern, "$options": "i"}},
                {"tags": {"$regex": pattern, "$options": "i"}},
                {"description": {"$regex": pattern, "$options": "i"}}],
    }
    if a.in_stock_only:
        query["stock"] = {"$gt": 0}
    cursor = ctx.db["products"].find(query, {"name": 1, "price": 1, "discount": 1, "stock": 1,
                                             "reserved": 1}).limit(a.limit * 3)
    docs = [d async for d in cursor]
    # Rank by how many query words appear in the name.
    docs.sort(key=lambda d: -sum(w.lower() in (d.get("name") or "").lower() for w in words))
    items = [_shape(d) for d in docs]
    if a.max_price is not None:
        items = [i for i in items if i["price_inr"] <= a.max_price]
    if a.min_price is not None:
        items = [i for i in items if i["price_inr"] >= a.min_price]
    return items[: a.limit]


async def search_products(ctx: ToolContext, a: SearchProductsArgs) -> dict:
    items = await _search_via_search_server(ctx, a)
    if items is None:
        items = await _search_via_mongo(ctx, a)
    for i in items:
        ctx.add_source("product", i["product_id"], i["name"] or "Product", f"/products/{i['product_id']}")
    return {"query": a.query, "count": len(items), "products": items}


class GetProductArgs(BaseModel):
    product_id: str = Field(min_length=24, max_length=24,
                            description="The 24-character product id from search_products.")


async def get_product(ctx: ToolContext, a: GetProductArgs) -> dict:
    try:
        oid = ObjectId(a.product_id)
    except (InvalidId, TypeError):
        raise ToolError("That is not a valid product id.")
    p = await ctx.db["products"].find_one({"_id": oid, "status": "active"})
    if not p:
        raise ToolError("No active product with that id.")
    out = _shape(p)
    out["description"] = (p.get("description") or "")[:1500]
    rp = p.get("returnPolicy") or {}
    out["return_policy"] = {
        "returnable": rp.get("enabled", True) and rp.get("type") != "no-return",
        "days": rp.get("days", 7),
        "type": rp.get("type", "full-refund"),
    }
    out["variants"] = [{"name": v.get("name"), "values": v.get("values")}
                       for v in (p.get("variants") or [])][:5]
    if p.get("categoryId"):
        cat = await ctx.db["categories"].find_one({"_id": p["categoryId"]}, {"name": 1})
        out["category"] = cat.get("name") if cat else None
    if p.get("sellerId"):
        seller = await ctx.db["sellerprofiles"].find_one({"_id": p["sellerId"]}, {"businessName": 1})
        out["seller"] = seller.get("businessName") if seller else None
    ctx.add_source("product", out["product_id"], out["name"] or "Product", f"/products/{out['product_id']}")
    return out


TOOLS = [
    Tool(
        name="search_products",
        description=(
            "Search Deligo's product catalogue. Returns name, price after discount (INR), "
            "MRP, discount, stock and rating for up to `limit` products. Use it for any question "
            "about what Deligo sells, prices or availability."
        ),
        args_model=SearchProductsArgs, handler=search_products, roles=EVERYONE,
        status="Searching products",
    ),
    Tool(
        name="get_product",
        description=(
            "Full details for one product by id: description, price, stock, variants, seller, "
            "category and its return policy. Use after search_products when the user asks about a "
            "specific item."
        ),
        args_model=GetProductArgs, handler=get_product, roles=EVERYONE,
        status="Looking up the product",
    ),
]
