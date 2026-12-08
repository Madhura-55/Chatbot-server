"""DemandTools against a real MCP server (in process), and the role gate on demand_tools()."""
import json

import pytest
from mcp import Client
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from chatbot.auth import UserContext
from chatbot.config import Settings
from chatbot.mcp_client import DemandTools, demand_tools

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def fake_demand_server() -> MCPServer:
    mcp = MCPServer(name="deligo-demand")

    @mcp.tool()
    def get_stock_alerts(days: int = 7) -> dict:
        """Products likely to run out within `days`."""
        return {"alerts": [{"name": "Ceramic Mug", "days_left": 3}], "days": days}

    @mcp.tool()
    def forecast_product_demand(product_id: str) -> dict:
        """Forecast one product."""
        raise ToolError("Access denied: not your product")

    return mcp


async def test_tools_are_prefixed_and_callable():
    async with Client(fake_demand_server()) as client:
        tools = DemandTools(client, list((await client.list_tools()).tools))
        names = {d["name"] for d in tools.definitions()}
        assert names == {"demand__get_stock_alerts", "demand__forecast_product_demand"}
        assert all(d["input_schema"]["type"] == "object" for d in tools.definitions())
        assert tools.owns("demand__get_stock_alerts") and not tools.owns("get_stock_alerts")

        ok = await tools.call("demand__get_stock_alerts", {"days": 5}, "tu1")
        assert ok["tool_use_id"] == "tu1" and "is_error" not in ok
        assert json.loads(ok["content"])["days"] == 5

        denied = await tools.call("demand__forecast_product_demand", {"product_id": "x"}, "tu2")
        assert denied["is_error"] and "Access denied" in denied["content"]


async def test_customers_never_connect():
    s = Settings(demand_jwt_secret="demand-secret-that-is-long-enough-xx")
    async with demand_tools(UserContext(sub="u", role="customer"), s) as tools:
        assert tools is None


async def test_unreachable_service_degrades_to_no_tools():
    s = Settings(demand_jwt_secret="demand-secret-that-is-long-enough-xx",
                 demand_server_url="http://127.0.0.1:9")
    async with demand_tools(UserContext(sub="u", role="seller", seller_id="sp1"), s) as tools:
        assert tools is None
