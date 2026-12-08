"""Tool registry: which tools each role gets."""
from __future__ import annotations

from ..auth import UserContext
from ..config import Settings
from . import orders, policies, products
from .base import Tool, ToolContext, ToolError, run_tool

ALL_TOOLS: list[Tool] = [*products.TOOLS, *orders.TOOLS, *policies.TOOLS]
BY_NAME = {t.name: t for t in ALL_TOOLS}


def tools_for(user: UserContext) -> list[Tool]:
    return [t for t in ALL_TOOLS if t.allowed_for(user)]


def web_search_tool(user: UserContext, settings: Settings) -> dict | None:
    """Anthropic's server-side web search. Signed-in users only, a few searches per turn."""
    if not settings.web_search_enabled or user.is_guest:
        return None
    return {
        "type": "web_search_20260318",
        "name": "web_search",
        "max_uses": settings.web_search_max_uses,
        "user_location": {"type": "approximate", "country": "IN", "timezone": "Asia/Kolkata"},
    }


__all__ = ["ALL_TOOLS", "BY_NAME", "Tool", "ToolContext", "ToolError", "run_tool", "tools_for",
           "web_search_tool"]
