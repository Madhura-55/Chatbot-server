"""Admin management API (role admin only): policies, reindexing, conversations, usage."""
from __future__ import annotations

import asyncio
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from loguru import logger
from pydantic import BaseModel, Field

from ..auth import UserContext, require_admin
from ..rag.chunking import load_documents

router = APIRouter(prefix="/v1/admin", tags=["admin"], dependencies=[Depends(require_admin)])

DOC_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,59}$")


def _policy_path(request: Request, doc_id: str) -> Path:
    if not DOC_ID.match(doc_id):
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            "Policy id: lowercase letters, digits, - and _ only (max 60)")
    return Path(request.app.state.settings.policies_dir) / f"{doc_id}.md"


# ---------------------------------------------------------------- policies

@router.get("/policies")
async def list_policies(request: Request):
    docs = load_documents(request.app.state.settings.policies_dir)
    return {"policies": [{"id": d.doc_id, "title": d.title, "chars": len(d.text)} for d in docs]}


@router.get("/policies/{doc_id}")
async def get_policy(doc_id: str, request: Request):
    path = _policy_path(request, doc_id)
    if not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Policy not found")
    return {"id": doc_id, "markdown": path.read_text(encoding="utf-8")}


class PolicyBody(BaseModel):
    markdown: str = Field(min_length=20, max_length=200_000)


@router.put("/policies/{doc_id}")
async def put_policy(doc_id: str, body: PolicyBody, request: Request, user: UserContext = Depends(require_admin)):
    path = _policy_path(request, doc_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body.markdown, encoding="utf-8")
    logger.info("Policy {} saved by admin {}", doc_id, user.sub)
    return {"id": doc_id, "saved": True, "note": "Run POST /v1/admin/reindex to make it searchable."}


@router.delete("/policies/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_policy(doc_id: str, request: Request, user: UserContext = Depends(require_admin)):
    path = _policy_path(request, doc_id)
    if not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Policy not found")
    path.unlink()
    logger.info("Policy {} deleted by admin {}", doc_id, user.sub)


# ---------------------------------------------------------------- reindex

class ReindexBody(BaseModel):
    force: bool = False
    use_batches: Optional[bool] = None


@router.post("/reindex", status_code=status.HTTP_202_ACCEPTED)
async def reindex(request: Request, body: ReindexBody = ReindexBody()):
    state = request.app.state
    if state.reindex.get("state") == "running":
        raise HTTPException(status.HTTP_409_CONFLICT, "A reindex is already running")
    state.reindex = {"state": "running", "started_at": time.time()}

    async def job():
        try:
            data = await asyncio.to_thread(state.rebuild_index, body.force, body.use_batches)
            state.reindex = {"state": "done", "finished_at": time.time(), "chunks": len(data.chunks),
                             "with_context": data.meta.get("with_context")}
        except Exception as exc:  # noqa: BLE001
            logger.exception("Reindex failed")
            state.reindex = {"state": "failed", "finished_at": time.time(), "error": str(exc)[:500]}

    task = asyncio.create_task(job())
    state.background_tasks.add(task)
    task.add_done_callback(state.background_tasks.discard)
    return state.reindex


@router.get("/reindex")
async def reindex_status(request: Request):
    return request.app.state.reindex


# ---------------------------------------------------------------- conversations and usage

@router.get("/conversations")
async def admin_conversations(request: Request, role: Optional[str] = None,
                              limit: int = Query(50, ge=1, le=200), skip: int = Query(0, ge=0)):
    docs = await request.app.state.store.admin_list(role=role, limit=limit, skip=skip)
    return {"conversations": [{
        "id": d["_id"], "owner_sub": d.get("owner_sub"), "role": d.get("role"), "title": d.get("title"),
        "turns": d.get("turns", 0), "usage": d.get("usage"), "tool_calls": d.get("tool_calls"),
        "feedback": d.get("feedback"), "updated_at": d.get("updated_at"),
    } for d in docs]}


@router.get("/conversations/{conversation_id}")
async def admin_conversation(conversation_id: str, request: Request):
    doc = await request.app.state.store.admin_get(conversation_id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    doc["id"] = doc.pop("_id")
    return doc


@router.get("/stats")
async def stats(request: Request, days: int = Query(7, ge=1, le=90)):
    since = datetime.now(timezone.utc) - timedelta(days=days)
    out = await request.app.state.store.stats(since)
    out["days"] = days
    out["index"] = request.app.state.index_meta
    return out
