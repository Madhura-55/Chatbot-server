"""Conversations, stored in MongoDB and owned by the verified user.

Each conversation keeps two lists:
- `transcript`: the exact Messages API turns (text, tool calls, tool results), replayed
  unchanged on the next turn so the model sees its own earlier work.
- `display`: what the chat window shows (user text, assistant text, sources).
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from pymongo import ASCENDING, DESCENDING, ReturnDocument

from .auth import UserContext
from .config import Settings

COLLECTION = "chat_conversations"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ConversationStore:
    def __init__(self, db, settings: Settings):
        self.col = db[COLLECTION]
        self.settings = settings

    async def ensure_indexes(self) -> None:
        await self.col.create_index([("owner_sub", ASCENDING), ("updated_at", DESCENDING)])
        await self.col.create_index("expires_at", expireAfterSeconds=0)

    def _ttl(self, user: UserContext) -> timedelta:
        days = (self.settings.guest_conversation_ttl_days if user.is_guest
                else self.settings.user_conversation_ttl_days)
        return timedelta(days=days)

    async def create(self, user: UserContext, first_message: str) -> dict:
        now = _now()
        doc = {
            "_id": uuid.uuid4().hex,
            "owner_sub": user.sub,
            "role": user.role,
            "title": first_message.strip()[:80],
            "transcript": [],
            "display": [],
            "turns": 0,
            "container_id": None,
            "usage": {"input_tokens": 0, "output_tokens": 0,
                      "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
                      "web_search_requests": 0},
            "tool_calls": {},
            "feedback": [],
            "created_at": now,
            "updated_at": now,
            "expires_at": now + self._ttl(user),
        }
        await self.col.insert_one(doc)
        return doc

    async def get_owned(self, conversation_id: str, user: UserContext) -> Optional[dict]:
        """Only the owner can read a conversation. Admins use the admin API instead."""
        return await self.col.find_one({"_id": conversation_id, "owner_sub": user.sub})

    async def list_owned(self, user: UserContext, limit: int = 20) -> list[dict]:
        cursor = (self.col.find({"owner_sub": user.sub},
                                {"title": 1, "updated_at": 1, "created_at": 1, "turns": 1})
                  .sort("updated_at", DESCENDING).limit(limit))
        return [d async for d in cursor]

    async def delete_owned(self, conversation_id: str, user: UserContext) -> bool:
        res = await self.col.delete_one({"_id": conversation_id, "owner_sub": user.sub})
        return res.deleted_count == 1

    async def append_turn(
        self,
        conversation_id: str,
        user: UserContext,
        *,
        transcript_items: list[dict],
        display_items: list[dict],
        usage: dict[str, int],
        tool_calls: dict[str, int],
        container_id: Optional[str],
    ) -> None:
        inc: dict[str, Any] = {"turns": 1}
        for k, v in usage.items():
            if v:
                inc[f"usage.{k}"] = v
        for name, n in tool_calls.items():
            inc[f"tool_calls.{name}"] = n
        update: dict[str, Any] = {
            "$push": {"transcript": {"$each": transcript_items},
                      "display": {"$each": display_items}},
            "$inc": inc,
            "$set": {"updated_at": _now(), "expires_at": _now() + self._ttl(user)},
        }
        if container_id:
            update["$set"]["container_id"] = container_id
        await self.col.update_one({"_id": conversation_id, "owner_sub": user.sub}, update)

    async def add_feedback(self, conversation_id: str, user: UserContext, *,
                           message_index: int, rating: str, comment: Optional[str]) -> bool:
        doc = await self.col.find_one_and_update(
            {"_id": conversation_id, "owner_sub": user.sub},
            {"$push": {"feedback": {"message_index": message_index, "rating": rating,
                                    "comment": (comment or "")[:500], "at": _now()}}},
            return_document=ReturnDocument.AFTER,
        )
        return doc is not None

    # ------------------------------------------------------------------ admin

    async def admin_list(self, *, role: Optional[str], limit: int, skip: int) -> list[dict]:
        query = {"role": role} if role else {}
        cursor = (self.col.find(query, {"transcript": 0})
                  .sort("updated_at", DESCENDING).skip(skip).limit(limit))
        return [d async for d in cursor]

    async def admin_get(self, conversation_id: str) -> Optional[dict]:
        return await self.col.find_one({"_id": conversation_id}, {"transcript": 0})

    async def stats(self, since: datetime) -> dict:
        pipeline = [
            {"$match": {"updated_at": {"$gte": since}}},
            {"$group": {
                "_id": None,
                "conversations": {"$sum": 1},
                "turns": {"$sum": "$turns"},
                "input_tokens": {"$sum": "$usage.input_tokens"},
                "output_tokens": {"$sum": "$usage.output_tokens"},
                "cache_read_input_tokens": {"$sum": "$usage.cache_read_input_tokens"},
                "cache_creation_input_tokens": {"$sum": "$usage.cache_creation_input_tokens"},
                "web_search_requests": {"$sum": "$usage.web_search_requests"},
            }},
        ]
        totals = {"conversations": 0, "turns": 0, "input_tokens": 0, "output_tokens": 0,
                  "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
                  "web_search_requests": 0}
        async for row in self.col.aggregate(pipeline):
            row.pop("_id", None)
            totals.update(row)

        by_role: dict[str, int] = {}
        async for row in self.col.aggregate([
            {"$match": {"updated_at": {"$gte": since}}},
            {"$group": {"_id": "$role", "n": {"$sum": 1}}},
        ]):
            by_role[row["_id"] or "unknown"] = row["n"]

        tools: dict[str, int] = {}
        feedback = {"up": 0, "down": 0}
        cursor = self.col.find({"updated_at": {"$gte": since}}, {"tool_calls": 1, "feedback": 1})
        async for doc in cursor:
            for name, n in (doc.get("tool_calls") or {}).items():
                tools[name] = tools.get(name, 0) + n
            for fb in doc.get("feedback") or []:
                if fb.get("rating") in feedback:
                    feedback[fb["rating"]] += 1
        return {**totals, "by_role": by_role, "tool_calls": tools, "feedback": feedback}
