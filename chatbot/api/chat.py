"""POST /v1/chat: one user message in, a Server-Sent Events stream out.

Events (each `data:` line is JSON):
  meta     {conversation_id}
  status   {text}             a tool is running ("Checking your orders")
  text     {text}             a piece of the reply
  sources  {sources: [...]}   products, orders, policies or web pages used
  done     {conversation_id, turns_left}
  error    {message}
"""
from __future__ import annotations

import asyncio
import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel, Field

from ..agent import AgentDeps, TurnResult, run_turn
from ..auth import UserContext, current_user
from ..mcp_client import demand_tools
from ..ratelimit import limiter

router = APIRouter(prefix="/v1", tags=["chat"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    conversation_id: Optional[str] = Field(default=None, max_length=64)


def _sse(event: dict) -> bytes:
    return f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n".encode()


@router.post("/chat")
async def chat(body: ChatRequest, request: Request, user: UserContext = Depends(current_user)):
    state = request.app.state
    s = state.settings
    text = body.message.strip()
    if not text:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Message is empty")
    if len(text) > s.max_message_chars:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY,
                            f"Message too long (max {s.max_message_chars} characters)")
    limiter.check(f"chat:{user.sub}",
                  s.guest_rate_limit_per_minute if user.is_guest else s.rate_limit_per_minute)

    store = state.store
    if body.conversation_id:
        convo = await store.get_owned(body.conversation_id, user)
        if convo is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
        if convo.get("turns", 0) >= s.max_turns_per_conversation:
            raise HTTPException(status.HTTP_409_CONFLICT,
                                "This conversation is full. Please start a new chat.")
    else:
        convo = await store.create(user, text)

    queue: asyncio.Queue = asyncio.Queue()
    deps = AgentDeps(client=state.anthropic, settings=s, db=state.db, http=state.http,
                     retriever=state.retriever)

    async def work() -> None:
        """Runs to completion and saves the turn even if the browser disconnects."""
        result = TurnResult()
        try:
            async with demand_tools(user, s) as demand:
                async for event in run_turn(deps, user, convo["transcript"], text, demand=demand,
                                            container_id=convo.get("container_id"), result=result):
                    await queue.put(event)
            display = [{"role": "user", "text": text},
                       {"role": "assistant", "text": result.text, "sources": result.sources}]
            await store.append_turn(convo["_id"], user, transcript_items=result.transcript_items,
                                    display_items=display, usage=result.usage,
                                    tool_calls=result.tool_calls, container_id=result.container_id)
            turns_left = s.max_turns_per_conversation - convo.get("turns", 0) - 1
            await queue.put({"type": "done", "conversation_id": convo["_id"], "turns_left": turns_left})
        except Exception:  # noqa: BLE001
            logger.exception("Chat turn failed")
            await queue.put({"type": "error", "message": "Something went wrong. Please try again."})
        finally:
            await queue.put(None)

    task = asyncio.create_task(work())
    state.background_tasks.add(task)
    task.add_done_callback(state.background_tasks.discard)

    async def stream():
        yield _sse({"type": "meta", "conversation_id": convo["_id"]})
        while True:
            event = await queue.get()
            if event is None:
                break
            yield _sse(event)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
