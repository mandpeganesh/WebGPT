"""
Embedding Service
-----------------
Generates vector embeddings for text chunks using OpenAI's
embedding API.
"""

import logging
from typing import Optional

from openai import OpenAI

from app.config import settings

logger = logging.getLogger(__name__)


class Embedder:
    """
    Generates text embeddings using OpenAI's embedding models.
    Supports batching for efficiency.
    """

    def __init__(self, model: Optional[str] = None):
        self.model = model or settings.EMBEDDING_MODEL
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (each is a list of floats).
        """
        if not texts:
            return []

        # OpenAI embedding API supports batching
        # Process in batches of 100 to stay within limits
        all_embeddings: list[list[float]] = []
        batch_size = 100

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            try:
                response = self.client.embeddings.create(
                    input=batch,
                    model=self.model,
                )

                batch_embeddings = [
                    item.embedding for item in response.data
                ]
                all_embeddings.extend(batch_embeddings)

                logger.debug(
                    f"Embedded batch {i // batch_size + 1}: "
                    f"{len(batch)} texts"
                )

            except Exception as e:
                logger.error(f"Embedding failed for batch starting at index {i}: {e}")
                raise

        logger.info(f"Generated {len(all_embeddings)} embeddings")
        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """
        Generate an embedding for a single query string.

        Args:
            query: The query text to embed.

        Returns:
            Embedding vector as a list of floats.
        """
        result = self.embed_texts([query])
        return result[0]
