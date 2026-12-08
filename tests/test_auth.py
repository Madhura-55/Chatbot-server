import time

import jwt
import pytest

from chatbot.auth import InvalidToken, decode_chat_token, mint_demand_token, UserContext
from chatbot.config import Settings
from tests.conftest import SECRET, USER_A, token

S = Settings(chat_jwt_secret=SECRET, demand_jwt_secret="demand-secret-that-is-long-enough-xx")


def test_valid_customer_token():
    u = decode_chat_token(token("customer"), S)
    assert u.sub == USER_A and u.role == "customer" and u.can_see_orders


def test_guest_token_has_no_orders():
    u = decode_chat_token(token("guest", sub="g-123"), S)
    assert u.is_guest and not u.can_see_orders


@pytest.mark.parametrize("claims_patch", [
    {"aud": "deligo-demand"},          # token for another service
    {"iss": "someone-else"},
    {"exp": int(time.time()) - 10},    # expired
    {"role": "superuser"},
])
def test_rejects_bad_claims(claims_patch):
    now = int(time.time())
    claims = {"iss": "deligo", "aud": "deligo-chatbot", "iat": now, "exp": now + 60,
              "sub": USER_A, "role": "customer", **claims_patch}
    with pytest.raises(InvalidToken):
        decode_chat_token(jwt.encode(claims, SECRET, algorithm="HS256"), S)


def test_rejects_wrong_secret():
    forged = jwt.encode({"iss": "deligo", "aud": "deligo-chatbot", "iat": 1, "exp": 2**31,
                         "sub": USER_A, "role": "admin"}, "not-the-secret-but-long-enough-123", algorithm="HS256")
    with pytest.raises(InvalidToken):
        decode_chat_token(forged, S)


def test_seller_needs_seller_id():
    with pytest.raises(InvalidToken):
        decode_chat_token(token("seller"), S)
    u = decode_chat_token(token("seller", seller_id="sp1"), S)
    assert u.is_seller and u.seller_id == "sp1"


def test_demand_token_matches_demand_service_claims():
    t = mint_demand_token(UserContext(sub="u1", role="seller", seller_id="sp1"), S)
    claims = jwt.decode(t, S.demand_jwt_secret, algorithms=["HS256"], audience="deligo-demand", issuer="deligo")
    assert claims["role"] == "seller" and claims["seller_id"] == "sp1" and claims["sub"] == "u1"
    assert mint_demand_token(UserContext(sub="u2", role="customer"), S) is None
