"""FastAPI application for the Deligo chatbot."""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from typing import Any, Optional

import anthropic
import httpx2
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from . import db as dbmod
from .api import admin, chat, conversations, seller
from .config import Settings, get_settings
from .rag.embeddings import make_embedder
from .rag.index import build_index, load_index
from .rag.retriever import Retriever
from .store import ConversationStore


def _setup_logging(level: str) -> None:
    logger.remove()
    logger.add(sys.stdout, level=level,
               format="<green>{time:HH:mm:ss}</green> | <level>{level: <7}</level> | {name}:{line} - {message}")


def create_app(
    settings: Optional[Settings] = None,
    *,
    db: Any = None,
    anthropic_client: Any = None,
    sync_anthropic_client: Any = None,
    embedder: Any = None,
    http_client: Any = None,
) -> FastAPI:
    settings = settings or get_settings()
    _setup_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        st = app.state
        st.settings = settings
        st.background_tasks = set()
        st.reindex = {"state": "idle"}

        st.db = db if db is not None else dbmod.connect(settings.mongodb_uri, settings.mongodb_db_name)
        st.store = ConversationStore(st.db, settings)
        try:
            await st.store.ensure_indexes()
        except Exception as exc:  # noqa: BLE001 - Mongo may come up later
            logger.warning("Could not create conversation indexes yet: {}", exc)

        st.anthropic_configured = bool(settings.anthropic_api_key) or anthropic_client is not None
        key = settings.anthropic_api_key or None
        st.anthropic = anthropic_client or anthropic.AsyncAnthropic(api_key=key)
        st.sync_anthropic = sync_anthropic_client or (anthropic.Anthropic(api_key=key)
                                                      if st.anthropic_configured else None)
        if not st.anthropic_configured:
            logger.warning("ANTHROPIC_API_KEY is not set: chat requests will fail until it is")

        st.http = http_client or httpx2.AsyncClient(timeout=10.0)
        st.embedder = embedder or make_embedder(settings)

        def load_retriever() -> None:
            data = load_index(settings.index_dir)
            if data is None:
                st.retriever, st.index_meta = None, {"loaded": False}
                logger.warning("No policy index at {}. Run: python -m scripts.ingest", settings.index_dir)
                return
            if data.meta.get("embedder") != st.embedder.name:
                logger.warning("Index was built with {} but the server uses {}; rebuild it",
                               data.meta.get("embedder"), st.embedder.name)
            st.retriever = Retriever(data, st.embedder, async_client=st.anthropic,
                                     rerank_model=settings.helper_model if st.anthropic_configured else None)
            st.index_meta = {"loaded": True, **data.meta}
            logger.info("Policy index loaded: {} chunks", len(data.chunks))

        def rebuild_index(force: bool = False, use_batches: Optional[bool] = None):
            data = build_index(settings, st.embedder, client=st.sync_anthropic, force=force,
                               use_batches=use_batches)
            load_retriever()
            return data

        st.rebuild_index = rebuild_index
        load_retriever()
        yield
        for task in list(st.background_tasks):
            task.cancel()
        if http_client is None:
            await st.http.aclose()
        if db is None:
            dbmod.close()

    app = FastAPI(title="Deligo Chatbot", version="2.0.0", lifespan=lifespan,
                  docs_url="/docs" if settings.debug else None, redoc_url=None)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=False,  # Auth is a bearer token, not cookies
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )
    for r in (chat.router, conversations.router, seller.router, admin.router):
        app.include_router(r)

    @app.get("/health", tags=["system"])
    async def health():
        return {"status": "ok", "service": "deligo-chatbot"}

    @app.get("/ready", tags=["system"])
    async def ready(request: Request):
        st = request.app.state
        mongo_ok = True
        try:
            await st.db.command("ping")
        except Exception:  # noqa: BLE001
            mongo_ok = False
        checks = {
            "mongo": mongo_ok,
            "anthropic_key": st.anthropic_configured,
            "chat_token_secret": bool(st.settings.chat_jwt_secret),
            "policy_index": bool(st.retriever and st.retriever.size),
            "demand_mcp": bool(st.settings.demand_jwt_secret),
        }
        ok = checks["mongo"] and checks["anthropic_key"] and checks["chat_token_secret"]
        return JSONResponse({"ready": ok, "checks": checks}, status_code=200 if ok else 503)

    return app


app = create_app()
