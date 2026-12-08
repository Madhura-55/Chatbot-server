"""Order tools. Always scoped to the verified user: `userId = token.sub`.

There is deliberately no argument for "whose orders"; a user can only ever see their own.
"""
from __future__ import annotations

from typing import Optional

from bson import ObjectId
from bson.errors import InvalidId
from pydantic import BaseModel, Field

from .base import ALL_SIGNED_IN, Tool, ToolContext, ToolError

STATUS_TEXT = {
    "pending": "Order placed, waiting for confirmation",
    "confirmed": "Confirmed by the seller",
    "packed": "Packed, waiting for pickup",
    "shipped": "Shipped, on its way",
    "delivered": "Delivered",
    "cancelled": "Cancelled",
    "refunded": "Refunded",
    "return-requested": "Return requested",
    "return-approved": "Return approved",
    "return-rejected": "Return rejected",
}


def _owner_filter(ctx: ToolContext) -> dict:
    try:
        return {"userId": ObjectId(ctx.user.sub)}
    except (InvalidId, TypeError):
        raise ToolError("Order history is not available for this account.")


async def _product_names(ctx: ToolContext, orders: list[dict]) -> dict:
    ids = {i.get("productId") for o in orders for i in (o.get("items") or []) if i.get("productId")}
    if not ids:
        return {}
    cursor = ctx.db["products"].find({"_id": {"$in": list(ids)}}, {"name": 1})
    return {d["_id"]: d.get("name") async for d in cursor}


def _summary(o: dict, names: dict) -> dict:
    items = [{"name": names.get(i.get("productId"), "Item"), "quantity": i.get("quantity", 1)}
             for i in (o.get("items") or [])]
    created = o.get("createdAt")
    return {
        "order_id": str(o["_id"]),
        "status": o.get("status"),
        "status_text": STATUS_TEXT.get(o.get("status"), o.get("status")),
        "total_inr": o.get("totalAmount"),
        "items": items,
        "placed_on": created.date().isoformat() if hasattr(created, "date") else created,
    }


class ListMyOrdersArgs(BaseModel):
    limit: int = Field(default=5, ge=1, le=10)
    status: Optional[str] = Field(default=None, description=(
        "Optional status filter: pending, confirmed, packed, shipped, delivered, cancelled, "
        "refunded, return-requested, return-approved, return-rejected."))


async def list_my_orders(ctx: ToolContext, a: ListMyOrdersArgs) -> dict:
    query = _owner_filter(ctx)
    if a.status:
        query["status"] = a.status
    cursor = ctx.db["orders"].find(query).sort("createdAt", -1).limit(a.limit)
    orders = [o async for o in cursor]
    names = await _product_names(ctx, orders)
    out = [_summary(o, names) for o in orders]
    for o in out:
        ctx.add_source("order", o["order_id"], f"Order {o['order_id'][-6:]}", "/orders")
    return {"count": len(out), "orders": out}


class GetOrderStatusArgs(BaseModel):
    order_id: str = Field(min_length=24, max_length=24,
                          description="The 24-character order id (from list_my_orders or the user).")


async def get_order_status(ctx: ToolContext, a: GetOrderStatusArgs) -> dict:
    try:
        oid = ObjectId(a.order_id)
    except (InvalidId, TypeError):
        raise ToolError("That is not a valid order id.")
    query = {"_id": oid, **_owner_filter(ctx)}
    order = await ctx.db["orders"].find_one(query)
    if not order:
        # Same answer whether the order does not exist or belongs to someone else.
        raise ToolError("No order with that id was found on this account.")
    names = await _product_names(ctx, [order])
    out = _summary(order, names)
    out["shipping_fee_inr"] = order.get("shippingFee")
    rr = order.get("returnRequest") or {}
    if rr:
        out["return_request"] = {"status": rr.get("status"), "reason": rr.get("reason")}
    if order.get("shipmentId"):
        s = await ctx.db["shipments"].find_one({"_id": order["shipmentId"]})
        if s:
            eta = s.get("estimatedDelivery")
            out["shipment"] = {
                "status": s.get("status"),
                "courier": s.get("courierPartner"),
                "tracking_number": s.get("trackingNumber"),
                "estimated_delivery": eta.date().isoformat() if hasattr(eta, "date") else eta,
                "latest_update": (s.get("events") or [{}])[-1].get("note")
                if s.get("events") else None,
            }
    ctx.add_source("order", out["order_id"], f"Order {out['order_id'][-6:]}", "/orders")
    return out


TOOLS = [
    Tool(
        name="list_my_orders",
        description=("List the signed-in user's own recent orders (newest first) with status, "
                     "total, items and date. Use for 'where is my order', 'my orders' and similar."),
        args_model=ListMyOrdersArgs, handler=list_my_orders, roles=ALL_SIGNED_IN,
        status="Checking your orders",
    ),
    Tool(
        name="get_order_status",
        description=("Status, items, shipment and tracking for one of the signed-in user's orders. "
                     "Only the user's own orders can be found."),
        args_model=GetOrderStatusArgs, handler=get_order_status, roles=ALL_SIGNED_IN,
        status="Checking the order",
    ),
]
