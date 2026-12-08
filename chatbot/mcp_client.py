"""MCP client for the demand-forecasting service (`DEMAND_SERVER_URL/mcp`).

Opened once per chat turn for sellers and admins. The bearer token is minted here from the
verified chat token (same claims as Deligo's /api/demand/mcp-token), so a seller only ever
reaches their own products. The service's tools are offered to the model with a `demand__`
prefix and calls are routed back through the open MCP session.
"""
from __future__ import annotations

import contextlib
import json
from typing import Any, AsyncIterator, Optional

from loguru import logger

from .auth import UserContext, mint_demand_token
from .config import Settings

PREFIX = "demand__"

STATUS = {
    "forecast_product_demand": "Forecasting demand",
    "get_stock_alerts": "Checking stock alerts",
    "top_demand_products": "Finding your top sellers",
    "suggest_restock": "Working out restock amounts",
    "compare_demand": "Comparing products",
}


def _field(obj: Any, snake: str, camel: str) -> Any:
    """mcp>=2 uses snake_case model fields, mcp<2 camelCase."""
    return getattr(obj, snake, None) if hasattr(obj, snake) else getattr(obj, camel, None)


class DemandTools:
    def __init__(self, client: Any, tools: list[Any]):
        self._client = client
        self._tools = {t.name: t for t in tools}

    def definitions(self) -> list[dict]:
        defs = []
        for name, t in sorted(self._tools.items()):
            schema = _field(t, "input_schema", "inputSchema") or {"type": "object", "properties": {}}
            defs.append({
                "name": PREFIX + name,
                "description": f"[Demand forecasting service] {t.description or name}",
                "input_schema": schema,
            })
        return defs

    def owns(self, tool_name: str) -> bool:
        return tool_name.startswith(PREFIX) and tool_name[len(PREFIX):] in self._tools

    @staticmethod
    def status(tool_name: str) -> str:
        return STATUS.get(tool_name[len(PREFIX):], "Checking demand forecasts")

    async def call(self, tool_name: str, arguments: Any, tool_use_id: str) -> dict:
        name = tool_name[len(PREFIX):]
        try:
            res = await self._client.call_tool(name, arguments if isinstance(arguments, dict) else {})
        except Exception as exc:  # noqa: BLE001
            logger.warning("Demand MCP call {} failed: {}", name, exc)
            return {"type": "tool_result", "tool_use_id": tool_use_id, "is_error": True,
                    "content": "The demand forecasting service did not respond. Try again later."}
        texts = []
        for block in res.content or []:
            if getattr(block, "type", None) == "text":
                texts.append(block.text)
        structured = _field(res, "structured_content", "structuredContent")
        if not texts and structured is not None:
            texts.append(json.dumps(structured, default=str))
        out = {"type": "tool_result", "tool_use_id": tool_use_id, "content": "\n".join(texts) or "(empty)"}
        if _field(res, "is_error", "isError"):
            out["is_error"] = True
        return out


@contextlib.asynccontextmanager
async def demand_tools(user: UserContext, settings: Settings) -> AsyncIterator[Optional[DemandTools]]:
    """Yields DemandTools, or None when the user is not a seller/admin or the service is down."""
    token = mint_demand_token(user, settings)
    if not token:
        yield None
        return
    try:
        from mcp import Client
        from mcp.client.streamable_http import streamable_http_client
        from mcp.shared._httpx_utils import create_mcp_http_client
    except ImportError:  # pragma: no cover
        logger.warning("mcp package not installed: demand tools disabled")
        yield None
        return

    url = settings.demand_server_url.rstrip("/") + "/mcp"
    stack = contextlib.AsyncExitStack()
    tools: Optional[DemandTools] = None
    try:
        http = create_mcp_http_client(headers={"Authorization": f"Bearer {token}"})
        client = await stack.enter_async_context(Client(streamable_http_client(url, http_client=http)))
        listed = await client.list_tools()
        tools = DemandTools(client, list(listed.tools))
    except Exception as exc:  # noqa: BLE001 - chat still works without forecasts
        logger.warning("Demand MCP unavailable at {}: {}", url, exc)
        with contextlib.suppress(Exception):
            await stack.aclose()
        yield None
        return
    try:
        yield tools
    finally:
        with contextlib.suppress(Exception):
            await stack.aclose()
