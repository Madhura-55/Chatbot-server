from datetime import datetime, timezone

import pytest
from bson import ObjectId

from chatbot.auth import UserContext
from chatbot.tools import tools_for, web_search_tool
from chatbot.tools.base import ToolContext, run_tool
from chatbot.tools.orders import TOOLS as ORDER_TOOLS
from chatbot.tools.products import TOOLS as PRODUCT_TOOLS
from tests.conftest import USER_A, USER_B

pytestmark = pytest.mark.anyio

GET_ORDER = next(t for t in ORDER_TOOLS if t.name == "get_order_status")
LIST_ORDERS = next(t for t in ORDER_TOOLS if t.name == "list_my_orders")
SEARCH = next(t for t in PRODUCT_TOOLS if t.name == "search_products")


@pytest.fixture
def anyio_backend():
    return "asyncio"


class NoSearchServer:
    async def get(self, *a, **kw):
        raise ConnectionError("search server down")


async def seed(db):
    p1 = ObjectId()
    await db["products"].insert_one({"_id": p1, "name": "Wireless Earphones X1", "price": 2000,
                                     "discount": 10, "stock": 5, "status": "active"})
    await db["products"].insert_one({"_id": ObjectId(), "name": "Hidden Draft Earphones", "price": 1,
                                     "stock": 5, "status": "draft"})
    order_a = ObjectId()
    order_b = ObjectId()
    now = datetime.now(timezone.utc)
    await db["orders"].insert_one({"_id": order_a, "userId": ObjectId(USER_A), "status": "shipped",
                                   "totalAmount": 1800, "items": [{"productId": p1, "quantity": 1}],
                                   "createdAt": now})
    await db["orders"].insert_one({"_id": order_b, "userId": ObjectId(USER_B), "status": "pending",
                                   "totalAmount": 999, "items": [], "createdAt": now})
    return order_a, order_b


def ctx(db, settings, user):
    return ToolContext(user=user, settings=settings, db=db, http=NoSearchServer())


async def test_user_cannot_read_another_users_order(mongo, settings):
    order_a, order_b = await seed(mongo)
    a = UserContext(sub=USER_A, role="customer")
    own = await run_tool(GET_ORDER, ctx(mongo, settings, a), {"order_id": str(order_a)}, "t1")
    assert "is_error" not in own and "Wireless Earphones X1" in own["content"]
    other = await run_tool(GET_ORDER, ctx(mongo, settings, a), {"order_id": str(order_b)}, "t2")
    assert other["is_error"] and "No order with that id" in other["content"]


async def test_list_orders_only_returns_own(mongo, settings):
    order_a, order_b = await seed(mongo)
    res = await run_tool(LIST_ORDERS, ctx(mongo, settings, UserContext(sub=USER_A, role="customer")), {}, "t")
    assert str(order_a) in res["content"] and str(order_b) not in res["content"]


async def test_extra_arguments_cannot_widen_scope(mongo, settings):
    _, order_b = await seed(mongo)
    res = await run_tool(GET_ORDER, ctx(mongo, settings, UserContext(sub=USER_A, role="customer")),
                         {"order_id": str(order_b), "user_id": USER_B}, "t")
    assert res["is_error"]


async def test_product_search_falls_back_to_mongo_and_hides_drafts(mongo, settings):
    await seed(mongo)
    c = ctx(mongo, settings, UserContext(sub="g", role="guest"))
    res = await run_tool(SEARCH, c, {"query": "earphones"}, "t")
    assert "Wireless Earphones X1" in res["content"] and "Hidden Draft" not in res["content"]
    assert '"price_inr": 1800.0' in res["content"]
    assert c.sources and c.sources[0]["kind"] == "product"


async def test_invalid_arguments_are_reported(mongo, settings):
    res = await run_tool(GET_ORDER, ctx(mongo, settings, UserContext(sub=USER_A, role="customer")),
                         {"order_id": "123"}, "t")
    assert res["is_error"] and "Invalid arguments" in res["content"]


def test_role_tool_sets(settings):
    guest = {t.name for t in tools_for(UserContext(sub="g", role="guest"))}
    customer = {t.name for t in tools_for(UserContext(sub=USER_A, role="customer"))}
    assert "list_my_orders" not in guest and "get_order_status" not in guest
    assert {"list_my_orders", "get_order_status", "search_policies", "search_products"} <= customer
    assert web_search_tool(UserContext(sub="g", role="guest"), settings) is None
    assert web_search_tool(UserContext(sub=USER_A, role="customer"), settings)["type"].startswith("web_search")


def test_tool_definitions_are_valid_schemas():
    for t in tools_for(UserContext(sub=USER_A, role="customer")):
        d = t.definition()
        assert d["input_schema"]["type"] == "object"
        assert d["input_schema"]["additionalProperties"] is False
