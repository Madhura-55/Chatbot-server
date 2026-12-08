"""Who is calling.

The browser gets a short-lived token from Deligo's `GET /api/chat/token`, which reads the
NextAuth session on the server and signs {sub, role, seller_id?} with CHAT_JWT_SECRET.
Every request here must carry it as `Authorization: Bearer <token>`. Nothing the browser
sends in the request body is used to decide who the user is or what they may see.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import jwt
from fastapi import Depends, Header, HTTPException, status

from .config import Settings, get_settings

ROLES = {"guest", "customer", "seller", "admin", "delivery", "support"}


@dataclass(frozen=True)
class UserContext:
    sub: str  # User _id, or a random id for guests
    role: str
    seller_id: Optional[str] = None
    name: Optional[str] = None

    @property
    def is_guest(self) -> bool:
        return self.role == "guest"

    @property
    def can_see_orders(self) -> bool:
        # Anyone signed in can see their own orders; guests have none.
        return not self.is_guest

    @property
    def is_seller(self) -> bool:
        return self.role == "seller" and bool(self.seller_id)

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


class InvalidToken(Exception):
    pass


def decode_chat_token(token: str, settings: Settings) -> UserContext:
    if not settings.chat_jwt_secret:
        raise InvalidToken("CHAT_JWT_SECRET is not configured")
    try:
        claims = jwt.decode(
            token,
            settings.chat_jwt_secret,
            algorithms=["HS256"],
            audience=settings.chat_jwt_audience,
            issuer=settings.chat_jwt_issuer,
            options={"require": ["exp", "iat", "sub", "role"]},
        )
    except jwt.PyJWTError as exc:
        raise InvalidToken(str(exc)) from exc

    role = claims.get("role")
    sub = claims.get("sub")
    if role not in ROLES or not isinstance(sub, str) or not sub:
        raise InvalidToken("bad claims")
    seller_id = claims.get("seller_id")
    if role == "seller" and not seller_id:
        raise InvalidToken("seller token without seller_id")
    return UserContext(sub=sub, role=role, seller_id=seller_id, name=claims.get("name"))


def current_user(
    authorization: Optional[str] = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> UserContext:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing bearer token",
                            headers={"WWW-Authenticate": "Bearer"})
    try:
        return decode_chat_token(authorization[7:].strip(), settings)
    except InvalidToken:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token",
                            headers={"WWW-Authenticate": "Bearer"})


def require_admin(user: UserContext = Depends(current_user)) -> UserContext:
    if not user.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admins only")
    return user


def require_seller(user: UserContext = Depends(current_user)) -> UserContext:
    if not (user.is_seller or user.is_admin):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Sellers only")
    return user


def mint_demand_token(user: UserContext, settings: Settings, ttl_seconds: int = 300) -> Optional[str]:
    """Token for the demand service's /mcp, with the same claims Deligo's
    /api/demand/mcp-token issues. Built only from the verified chat token."""
    if not settings.demand_jwt_secret or not (user.is_seller or user.is_admin):
        return None
    now = int(time.time())
    claims = {"iss": settings.demand_jwt_issuer, "aud": settings.demand_jwt_audience,
              "iat": now, "exp": now + ttl_seconds, "sub": user.sub, "role": user.role}
    if user.is_seller:
        claims["seller_id"] = user.seller_id
    return jwt.encode(claims, settings.demand_jwt_secret, algorithm="HS256")


def mint_chat_token(*, sub: str, role: str, secret: str, seller_id: Optional[str] = None,
                    ttl_seconds: int = 600, issuer: str = "deligo",
                    audience: str = "deligo-chatbot") -> str:
    """Same claims Deligo's /api/chat/token issues. Used by tests and `python -m chatbot.devtoken`."""
    now = int(time.time())
    claims = {"iss": issuer, "aud": audience, "iat": now, "exp": now + ttl_seconds,
              "sub": sub, "role": role}
    if seller_id:
        claims["seller_id"] = seller_id
    return jwt.encode(claims, secret, algorithm="HS256")
