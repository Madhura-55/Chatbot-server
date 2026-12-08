"""Small in-memory sliding-window rate limiter (one server process)."""
from __future__ import annotations

import time
from collections import defaultdict, deque

from fastapi import HTTPException, status


class RateLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, limit_per_minute: int) -> None:
        now = time.monotonic()
        window = self._hits[key]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= limit_per_minute:
            retry = int(60 - (now - window[0])) + 1
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                                "Too many messages, please wait a moment.",
                                headers={"Retry-After": str(retry)})
        window.append(now)

    def reset(self) -> None:
        self._hits.clear()


limiter = RateLimiter()
