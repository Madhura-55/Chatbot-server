"""The user's own conversations."""
from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from ..auth import UserContext, current_user

router = APIRouter(prefix="/v1/conversations", tags=["conversations"])


def _public(doc: dict) -> dict:
    return {
        "id": doc["_id"],
        "title": doc.get("title"),
        "created_at": doc.get("created_at"),
        "updated_at": doc.get("updated_at"),
        "turns": doc.get("turns", 0),
    }


@router.get("")
async def list_conversations(request: Request, user: UserContext = Depends(current_user)):
    docs = await request.app.state.store.list_owned(user)
    return {"conversations": [_public(d) for d in docs]}


@router.get("/{conversation_id}")
async def get_conversation(conversation_id: str, request: Request,
                           user: UserContext = Depends(current_user)):
    doc = await request.app.state.store.get_owned(conversation_id, user)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    s = request.app.state.settings
    return {**_public(doc), "messages": doc.get("display", []),
            "turns_left": s.max_turns_per_conversation - doc.get("turns", 0)}


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(conversation_id: str, request: Request,
                              user: UserContext = Depends(current_user)):
    if not await request.app.state.store.delete_owned(conversation_id, user):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")


class Feedback(BaseModel):
    message_index: int = Field(ge=0)
    rating: Literal["up", "down"]
    comment: Optional[str] = Field(default=None, max_length=500)


@router.post("/{conversation_id}/feedback", status_code=status.HTTP_204_NO_CONTENT)
async def feedback(conversation_id: str, body: Feedback, request: Request,
                   user: UserContext = Depends(current_user)):
    ok = await request.app.state.store.add_feedback(conversation_id, user, message_index=body.message_index,
                                                    rating=body.rating, comment=body.comment)
    if not ok:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
