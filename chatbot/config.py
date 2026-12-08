"""Settings, loaded from environment variables (and `.env`)."""
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8",
                                      case_sensitive=False, extra="ignore")

    # Server
    host: str = "0.0.0.0"
    port: int = 8005
    debug: bool = False
    cors_origins: str = "http://localhost:3000"

    # MongoDB (shared with the Deligo app)
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "test"

    # Identity: tokens minted by Deligo's GET /api/chat/token
    chat_jwt_secret: str = ""
    chat_jwt_issuer: str = "deligo"
    chat_jwt_audience: str = "deligo-chatbot"

    # Anthropic
    anthropic_api_key: str = ""
    chat_model: str = "claude-opus-5-5"
    chat_effort: str = "low"
    chat_max_tokens: int = 8000
    # Server-side fallback when the chat model declines a request (beta).
    chat_refusal_fallback: bool = True
    # Cheaper model for background work: chunk context, reranking.
    helper_model: str = "claude-haiku-5-5"
    max_tool_rounds: int = 6

    # Web search (Anthropic server tool)
    web_search_enabled: bool = True
    web_search_max_uses: int = 3

    # Other Deligo services
    search_server_url: str = "http://localhost:8002"
    demand_server_url: str = "http://localhost:8004"
    demand_jwt_secret: str = ""
    demand_jwt_issuer: str = "deligo"
    demand_jwt_audience: str = "deligo-demand"

    # RAG
    gemini_api_key: str = ""
    gemini_embedding_model: str = "gemini-embedding-001"
    policies_dir: str = "./data/policies"
    index_dir: str = "./index"
    chunk_max_tokens: int = 400
    chunk_overlap_tokens: int = 60
    retrieval_top_k: int = 4
    retrieval_candidates: int = 20
    rerank_enabled: bool = True
    contextualize_with_batches: bool = True

    # Conversations and limits
    max_message_chars: int = 2000
    # The full transcript is replayed unchanged each turn, so long chats are capped
    # rather than trimmed; the widget then offers a new chat.
    max_turns_per_conversation: int = 30
    guest_conversation_ttl_days: int = 7
    user_conversation_ttl_days: int = 30
    rate_limit_per_minute: int = 20
    guest_rate_limit_per_minute: int = 8
    seller_assistant_rate_limit_per_minute: int = 10

    log_level: str = Field(default="INFO")

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
