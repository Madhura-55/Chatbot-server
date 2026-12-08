"""The chat agent: Claude with Deligo's tools, in a streamed tool-use loop.

One call to `run_turn` handles one user message:
  1. send the conversation so far + the new message, with the tools this user's role allows
  2. stream the reply text to the browser as it is written
  3. if the model asked for tools, run them all in parallel and send the results back
  4. repeat until the model answers without tools (or the round limit is hit)

The conversation transcript is append-only: earlier turns are replayed exactly as they were
returned, which keeps the prompt cache warm and is what the API expects.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

import anthropic
from loguru import logger

from .auth import UserContext
from .config import Settings
from .mcp_client import DemandTools
from .prompts import system_prompt
from .tools import BY_NAME, ToolContext, run_tool, tools_for, web_search_tool

FALLBACK_BETA = "server-side-fallback-2026-07-01"

REFUSAL_TEXT = ("Sorry, I can't help with that. I can help with Deligo products, your orders "
                "and our policies.")
ERROR_TEXT = ("Sorry, I'm having trouble answering right now. Please try again in a moment, or "
              "contact support@deligo.live.")


@dataclass
class TurnResult:
    transcript_items: list[dict] = field(default_factory=list)
    text: str = ""
    sources: list[dict] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=lambda: {
        "input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0, "web_search_requests": 0})
    tool_calls: dict[str, int] = field(default_factory=dict)
    container_id: Optional[str] = None
    stop: str = "end_turn"


@dataclass
class AgentDeps:
    client: Any  # anthropic.AsyncAnthropic
    settings: Settings
    db: Any
    http: Any
    retriever: Any = None


def _dump(block: Any) -> dict:
    if isinstance(block, dict):
        return block
    return block.model_dump(mode="json", exclude_none=True)


def _add_usage(total: dict[str, int], usage: Any) -> None:
    if usage is None:
        return
    for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
        total[key] += int(getattr(usage, key, 0) or 0)
    stu = getattr(usage, "server_tool_use", None)
    if stu is not None:
        total["web_search_requests"] += int(getattr(stu, "web_search_requests", 0) or 0)


def _web_sources(content: list[Any]) -> list[dict]:
    out = []
    for block in content:
        for c in getattr(block, "citations", None) or []:
            url = getattr(c, "url", None)
            if url:
                out.append({"kind": "web", "ref": url, "title": getattr(c, "title", None) or url, "url": url})
    return out


def _open_stream(deps: AgentDeps, kwargs: dict):
    if deps.settings.chat_refusal_fallback:
        return deps.client.beta.messages.stream(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
    return deps.client.messages.stream(**kwargs)


async def run_turn(
    deps: AgentDeps,
    user: UserContext,
    transcript: list[dict],
    user_text: str,
    *,
    demand: Optional[DemandTools] = None,
    container_id: Optional[str] = None,
    result: Optional[TurnResult] = None,
) -> AsyncIterator[dict]:
    """Yields events for the browser: status / text / sources / done. Fills `result`."""
    s = deps.settings
    result = result if result is not None else TurnResult()
    result.container_id = container_id

    role_tools = tools_for(user)
    tool_defs = [t.definition() for t in role_tools]
    if demand is not None:
        tool_defs.extend(demand.definitions())
    web = web_search_tool(user, s)
    if web:
        tool_defs.append(web)
    allowed = {t.name for t in role_tools}

    ctx = ToolContext(user=user, settings=s, db=deps.db, http=deps.http, retriever=deps.retriever)
    user_msg = {"role": "user", "content": [{"type": "text", "text": user_text}]}
    messages = list(transcript) + [user_msg]
    result.transcript_items.append(user_msg)
    texts: list[str] = []
    system = [{"type": "text", "text": system_prompt(user.role), "cache_control": {"type": "ephemeral"}}]

    rounds = 0
    pauses = 0
    while True:
        last_round = rounds >= s.max_tool_rounds
        kwargs: dict[str, Any] = {
            "model": s.chat_model,
            "max_tokens": s.chat_max_tokens,
            "system": system,
            "messages": messages,
            "tools": tool_defs,
            "output_config": {"effort": s.chat_effort},
            "cache_control": {"type": "ephemeral"},
        }
        if last_round:
            kwargs["tool_choice"] = {"type": "none"}
        if result.container_id:
            kwargs["container"] = result.container_id

        try:
            async with _open_stream(deps, kwargs) as stream:
                async for event in stream:
                    etype = getattr(event, "type", None)
                    if etype == "text":
                        yield {"type": "text", "text": event.text}
                    elif etype == "content_block_start":
                        block = event.content_block
                        if getattr(block, "type", None) == "server_tool_use":
                            yield {"type": "status", "text": "Searching the web"}
                        elif getattr(block, "type", None) == "text" and texts:
                            yield {"type": "text", "text": "\n\n"}
                message = await stream.get_final_message()
        except anthropic.APIStatusError as exc:
            logger.error("Model request failed ({}): {}", exc.status_code, exc.message)
            result.stop = "error"
            yield {"type": "text", "text": ERROR_TEXT}
            texts.append(ERROR_TEXT)
            break
        except anthropic.APIConnectionError as exc:
            logger.error("Model connection failed: {}", exc)
            result.stop = "error"
            yield {"type": "text", "text": ERROR_TEXT}
            texts.append(ERROR_TEXT)
            break

        _add_usage(result.usage, getattr(message, "usage", None))
        container = getattr(message, "container", None)
        if container is not None and getattr(container, "id", None):
            result.container_id = container.id
        for block in message.content:
            if getattr(block, "type", None) == "text" and block.text:
                texts.append(block.text)
        for src in _web_sources(message.content):
            if src not in ctx.sources:
                ctx.sources.append(src)

        stop = message.stop_reason
        tool_uses = [b for b in message.content if getattr(b, "type", None) == "tool_use"]
        assistant_msg = {"role": "assistant", "content": [_dump(b) for b in message.content]}

        if stop == "pause_turn" and pauses < 3:
            # A server tool (web search) paused; send the same turn back to resume it.
            pauses += 1
            messages.append(assistant_msg)
            result.transcript_items.append(assistant_msg)
            continue

        if stop == "refusal":
            result.stop = "refusal"
            if not texts:
                yield {"type": "text", "text": REFUSAL_TEXT}
                texts.append(REFUSAL_TEXT)
            # A refused message can end mid tool call; keep it out of the stored history.
            if not tool_uses:
                result.transcript_items.append(assistant_msg)
            break

        if not tool_uses or stop == "max_tokens":
            if tool_uses:  # Truncated tool input: don't run it, don't store a dangling call.
                result.stop = "max_tokens"
                if not texts:
                    yield {"type": "text", "text": ERROR_TEXT}
                    texts.append(ERROR_TEXT)
            else:
                result.stop = stop or "end_turn"
                result.transcript_items.append(assistant_msg)
            break

        # Run every requested tool concurrently and answer them in one message.
        messages.append(assistant_msg)
        result.transcript_items.append(assistant_msg)
        jobs = []
        for tu in tool_uses:
            result.tool_calls[tu.name] = result.tool_calls.get(tu.name, 0) + 1
            if tu.name in allowed:
                tool = BY_NAME[tu.name]
                yield {"type": "status", "text": tool.status}
                jobs.append(run_tool(tool, ctx, tu.input, tu.id))
            elif demand is not None and demand.owns(tu.name):
                yield {"type": "status", "text": DemandTools.status(tu.name)}
                jobs.append(demand.call(tu.name, tu.input, tu.id))
            else:
                jobs.append(_unknown_tool(tu.id, tu.name))
        tool_results = await asyncio.gather(*jobs)
        results_msg = {"role": "user", "content": list(tool_results)}
        messages.append(results_msg)
        result.transcript_items.append(results_msg)
        rounds += 1

    result.text = "\n\n".join(t for t in texts if t)
    result.sources = ctx.sources
    yield {"type": "sources", "sources": ctx.sources}


async def _unknown_tool(tool_use_id: str, name: str) -> dict:
    return {"type": "tool_result", "tool_use_id": tool_use_id, "is_error": True,
            "content": f"The tool {name} is not available to this user."}
