"""
Embedding Service (Google GenAI)

Generates text embeddings via Google's Gemini embedding API
for use with ChromaDB. Kept separate from chat generation, which
is handled by OpenRouter (see openrouter_service.py).
"""

from google import genai
from google.genai import types
from loguru import logger

from config import get_settings


class EmbeddingService:
    """Service for generating text embeddings via Google GenAI."""

    def __init__(self):
        self.settings = get_settings()
        self._client = genai.Client(api_key=self.settings.gemini_api_key)

    def embed_text(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
        """
        Generate an embedding vector for a single piece of text.

        task_type options: 'RETRIEVAL_DOCUMENT', 'RETRIEVAL_QUERY'
        """
        result = self._client.models.embed_content(
            model=self.settings.gemini_embedding_model,
            contents=text,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        return result.embeddings[0].values

    def embed_batch(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        """Generate embeddings for a batch of texts."""
        import time
        embeddings = []
        for i, text in enumerate(texts):
            # Add a small delay between requests to avoid 503/rate limits
            if i > 0:
                time.sleep(1)
            embeddings.append(self.embed_text(text, task_type=task_type))
        return embeddings