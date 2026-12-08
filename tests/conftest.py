import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CHAT_JWT_SECRET", "test-chat-secret-that-is-long-enough-32b")
os.environ.setdefault("DEMAND_JWT_SECRET", "")
os.environ.setdefault("GEMINI_API_KEY", "")
os.environ.setdefault("ANTHROPIC_API_KEY", "")

from anthropic.types.beta import BetaMessage  # noqa: E402
from bson import ObjectId  # noqa: E402
from mongomock_motor import AsyncMongoMockClient  # noqa: E402

from chatbot.auth import mint_chat_token  # noqa: E402
from chatbot.config import Settings  # noqa: E402
from chatbot.rag.embeddings import HashingEmbedder  # noqa: E402

SECRET = os.environ["CHAT_JWT_SECRET"]
USER_A = str(ObjectId())
USER_B = str(ObjectId())
SELLER_USER = str(ObjectId())
SELLER_PROFILE = str(ObjectId())


def token(role="customer", sub=USER_A, **kw):
    return mint_chat_token(sub=sub, role=role, secret=SECRET, **kw)


def auth(role="customer", sub=USER_A, **kw):
    return {"Authorization": f"Bearer {token(role, sub, **kw)}"}


def make_message(content, stop_reason="end_turn", **usage):
    return BetaMessage.model_validate({
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": content, "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": usage.get("input_tokens", 10), "output_tokens": usage.get("output_tokens", 5)},
    })


class FakeStream:
    def __init__(self, message):
        self.message = message

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def __aiter__(self):
        async def gen():
            for block in self.message.content:
                yield SimpleNamespace(type="content_block_start", content_block=block)
                if block.type == "text":
                    yield SimpleNamespace(type="text", text=block.text)
        return gen()

    async def get_final_message(self):
        return self.message


class FakeAnthropic:
    """Plays back scripted responses and records every request."""

    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.requests = []
        self.created = []
        self.create_responses = []
        outer = self

        class _Messages:
            def stream(self, **kw):
                outer.requests.append(kw)
                return FakeStream(outer.responses.pop(0))

            async def create(self, **kw):
                outer.created.append(kw)
                return outer.create_responses.pop(0)

        self.messages = _Messages()
        self.beta = SimpleNamespace(messages=_Messages())


@pytest.fixture
def settings(tmp_path):
    return Settings(chat_jwt_secret=SECRET, index_dir=str(tmp_path / "index"),
                    policies_dir=str(ROOT / "data" / "policies"), web_search_enabled=True,
                    rerank_enabled=False, demand_jwt_secret="", anthropic_api_key="")


@pytest.fixture
def mongo():
    return AsyncMongoMockClient(tz_aware=True)["deligo_test"]


@pytest.fixture
def fake_llm():
    return FakeAnthropic()


@pytest.fixture
def app(settings, mongo, fake_llm):
    from chatbot.main import create_app
    from chatbot.ratelimit import limiter
    limiter.reset()
    return create_app(settings, db=mongo, anthropic_client=fake_llm, sync_anthropic_client=None,
                      embedder=HashingEmbedder())
