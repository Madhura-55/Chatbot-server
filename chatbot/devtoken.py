"""Mint a chat token for local testing (same claims as Deligo's /api/chat/token).

    python -m chatbot.devtoken --role customer --sub <user _id>
    python -m chatbot.devtoken --role seller --sub <user _id> --seller-id <SellerProfile _id>
"""
import argparse

from .auth import mint_chat_token
from .config import get_settings

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="customer",
                    choices=["guest", "customer", "seller", "admin", "delivery", "support"])
    ap.add_argument("--sub", default="guest-dev")
    ap.add_argument("--seller-id")
    ap.add_argument("--ttl", type=int, default=3600)
    a = ap.parse_args()
    s = get_settings()
    if not s.chat_jwt_secret:
        raise SystemExit("Set CHAT_JWT_SECRET first")
    print(mint_chat_token(sub=a.sub, role=a.role, seller_id=a.seller_id, secret=s.chat_jwt_secret,
                          ttl_seconds=a.ttl, issuer=s.chat_jwt_issuer, audience=s.chat_jwt_audience))
