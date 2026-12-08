import json
from datetime import datetime, timezone

from bson import ObjectId
from fastapi.testclient import TestClient

from tests.conftest import SELLER_PROFILE, SELLER_USER, USER_A, USER_B, auth, make_message


def events(resp):
    return [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]


def test_chat_requires_token(app):
    with TestClient(app) as c:
        assert c.post("/v1/chat", json={"message": "hi"}).status_code == 401
        bad = {"Authorization": "Bearer not-a-jwt"}
        assert c.post("/v1/chat", json={"message": "hi"}, headers=bad).status_code == 401


def test_body_user_id_is_ignored(app, fake_llm, mongo):
    """Sending someone else's id in the body changes nothing: identity comes from the token."""
    fake_llm.responses = [make_message([{"type": "text", "text": "Hello!"}])]
    with TestClient(app) as c:
        r = c.post("/v1/chat", json={"message": "hi", "user_id": USER_B}, headers=auth(sub=USER_A))
        assert r.status_code == 200
        cid = events(r)[0]["conversation_id"]
    import asyncio
    doc = asyncio.get_event_loop_policy().new_event_loop().run_until_complete(
        mongo["chat_conversations"].find_one({"_id": cid}))
    assert doc["owner_sub"] == USER_A


def test_full_turn_with_parallel_tools(app, fake_llm, mongo):
    order_id = ObjectId()
    import asyncio
    loop = asyncio.new_event_loop()
    loop.run_until_complete(mongo["orders"].insert_one({
        "_id": order_id, "userId": ObjectId(USER_A), "status": "shipped", "totalAmount": 1299,
        "items": [], "createdAt": datetime.now(timezone.utc)}))

    fake_llm.responses = [
        make_message([
            {"type": "tool_use", "id": "tu1", "name": "list_my_orders", "input": {"limit": 3}},
            {"type": "tool_use", "id": "tu2", "name": "search_policies", "input": {"query": "refund time"}},
        ], stop_reason="tool_use"),
        make_message([{"type": "text", "text": "Your order is on its way."}]),
    ]
    with TestClient(app) as c:
        r = c.post("/v1/chat", json={"message": "where is my order and when do refunds arrive?"},
                   headers=auth())
        ev = events(r)
        kinds = [e["type"] for e in ev]
        assert kinds[0] == "meta" and kinds[-1] == "done"
        assert {"Checking your orders", "Checking Deligo's policies"} <= {e["text"] for e in ev if e["type"] == "status"}
        assert "".join(e["text"] for e in ev if e["type"] == "text") == "Your order is on its way."
        sources = next(e for e in ev if e["type"] == "sources")["sources"]
        assert any(s["kind"] == "order" for s in sources)

        # Both tool results go back in ONE user message, in the second request.
        second = fake_llm.requests[1]["messages"]
        results = second[-1]["content"]
        assert [b["tool_use_id"] for b in results] == ["tu1", "tu2"]
        assert str(order_id) in results[0]["content"]
        assert results[1]["is_error"]  # No index built in this test

        cid = ev[0]["conversation_id"]
        convo = c.get(f"/v1/conversations/{cid}", headers=auth()).json()
        assert [m["role"] for m in convo["messages"]] == ["user", "assistant"]

        # Another user cannot read or continue it.
        assert c.get(f"/v1/conversations/{cid}", headers=auth(sub=USER_B)).status_code == 404
        r2 = c.post("/v1/chat", json={"message": "hi", "conversation_id": cid}, headers=auth(sub=USER_B))
        assert r2.status_code == 404

        # The owner's next turn replays the stored transcript unchanged.
        fake_llm.responses = [make_message([{"type": "text", "text": "Anything else?"}])]
        c.post("/v1/chat", json={"message": "thanks", "conversation_id": cid}, headers=auth())
        replay = fake_llm.requests[2]["messages"]
        assert replay[:4] == second[:4] or replay[:3] == second[:3]
        assert replay[-1]["content"][0]["text"] == "thanks"


def test_guest_gets_no_order_tools_and_no_web_search(app, fake_llm):
    fake_llm.responses = [make_message([{"type": "text", "text": "Hi!"}])]
    with TestClient(app) as c:
        c.post("/v1/chat", json={"message": "hi"}, headers=auth("guest", sub="guest-1"))
    names = {t["name"] for t in fake_llm.requests[0]["tools"]}
    assert "list_my_orders" not in names and "web_search" not in names
    assert "search_products" in names


def test_model_cannot_call_tool_outside_its_role(app, fake_llm):
    fake_llm.responses = [
        make_message([{"type": "tool_use", "id": "x", "name": "list_my_orders", "input": {}}], stop_reason="tool_use"),
        make_message([{"type": "text", "text": "Please sign in."}]),
    ]
    with TestClient(app) as c:
        c.post("/v1/chat", json={"message": "my orders"}, headers=auth("guest", sub="guest-2"))
    result = fake_llm.requests[1]["messages"][-1]["content"][0]
    assert result["is_error"] and "not available" in result["content"]


def test_refusal_is_handled(app, fake_llm):
    fake_llm.responses = [make_message([], stop_reason="refusal")]
    with TestClient(app) as c:
        ev = events(c.post("/v1/chat", json={"message": "x"}, headers=auth()))
    assert "can't help" in "".join(e.get("text", "") for e in ev if e["type"] == "text")


def test_admin_api_is_admin_only(app):
    with TestClient(app) as c:
        assert c.get("/v1/admin/stats", headers=auth("customer")).status_code == 403
        r = c.get("/v1/admin/policies", headers=auth("admin"))
        assert r.status_code == 200 and any(p["id"] == "return_policy" for p in r.json()["policies"])
        assert c.get("/v1/admin/policies/..%2Fsecrets", headers=auth("admin")).status_code in (400, 404)
        assert c.put("/v1/admin/policies/Bad.Name", json={"markdown": "x" * 30},
                     headers=auth("admin")).status_code == 400
        stats = c.get("/v1/admin/stats", headers=auth("admin")).json()
        assert "conversations" in stats and "tool_calls" in stats


def test_seller_assistant(app, fake_llm):
    listing = {"title": "Steel Bottle 1L", "category": "Home & Kitchen", "description": "<p>Keeps cold.</p>",
               "suggestedPrice": 499, "pricingStrategy": "Value-based", "keywords": ["bottle"]}
    fake_llm.create_responses = [make_message([{"type": "text", "text": json.dumps(listing)}])]
    with TestClient(app) as c:
        body = {"task": "generate-listing", "payload": {"name": "steel bottle", "costPrice": 200}}
        assert c.post("/v1/seller/assistant", json=body, headers=auth("customer")).status_code == 403
        r = c.post("/v1/seller/assistant", json=body,
                   headers=auth("seller", sub=SELLER_USER, seller_id=SELLER_PROFILE))
        assert r.status_code == 200 and r.json()["data"]["suggestedPrice"] == 499
        fmt = fake_llm.created[0]["output_config"]["format"]
        assert fmt["type"] == "json_schema"


def test_health_and_ready(app):
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        r = c.get("/ready")
        assert r.json()["checks"]["chat_token_secret"] is True
