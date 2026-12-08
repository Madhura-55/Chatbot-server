"""Tool plumbing: definitions, per-role selection, validated execution.

Each tool declares the roles that may use it. The user's identity reaches a tool only
through ToolContext (built from the verified token), never through tool arguments, so the
model cannot ask for someone else's data.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional, Type

from loguru import logger
from pydantic import BaseModel, ValidationError

from ..auth import UserContext
from ..config import Settings


@dataclass
class ToolContext:
    user: UserContext
    settings: Settings
    db: Any
    http: Any  # httpx2.AsyncClient
    retriever: Any = None
    sources: list[dict] = field(default_factory=list)

    def add_source(self, kind: str, ref: str, title: str, url: Optional[str] = None) -> None:
        item = {"kind": kind, "ref": ref, "title": title}
        if url:
            item["url"] = url
        if item not in self.sources:
            self.sources.append(item)


class ToolError(Exception):
    """An expected failure whose message is safe to show the model (and the user)."""


Handler = Callable[[ToolContext, Any], Awaitable[Any]]


@dataclass
class Tool:
    name: str
    description: str
    args_model: Type[BaseModel]
    handler: Handler
    roles: frozenset[str]
    status: str  # Shown in the chat window while the tool runs

    def definition(self) -> dict:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        schema.setdefault("additionalProperties", False)
        return {"name": self.name, "description": self.description, "input_schema": schema}

    def allowed_for(self, user: UserContext) -> bool:
        if user.role not in self.roles:
            return False
        if "seller" in self.roles and user.role == "seller" and not user.seller_id:
            return False
        return True


def to_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    return json.dumps(result, ensure_ascii=False, default=str)


async def run_tool(tool: Tool, ctx: ToolContext, raw_input: Any, tool_use_id: str) -> dict:
    """Validate the model's arguments, run the tool and build the tool_result block."""
    try:
        args = tool.args_model.model_validate(raw_input if isinstance(raw_input, dict) else {})
    except ValidationError as exc:
        return {"type": "tool_result", "tool_use_id": tool_use_id, "is_error": True,
                "content": f"Invalid arguments: {exc.errors(include_url=False)}"}
    try:
        result = await tool.handler(ctx, args)
        return {"type": "tool_result", "tool_use_id": tool_use_id, "content": to_text(result)}
    except ToolError as exc:
        return {"type": "tool_result", "tool_use_id": tool_use_id, "is_error": True,
                "content": str(exc)}
    except Exception:  # noqa: BLE001 - never leak internals to the model
        logger.exception("Tool {} failed", tool.name)
        return {"type": "tool_result", "tool_use_id": tool_use_id, "is_error": True,
                "content": "This lookup failed because of an internal error. Tell the user it is "
                           "temporarily unavailable."}


ALL_SIGNED_IN = frozenset({"customer", "seller", "admin", "delivery", "support"})
EVERYONE = ALL_SIGNED_IN | {"guest"}
