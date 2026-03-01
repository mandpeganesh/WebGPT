"""
Redis Cache Service
-------------------
Provides async Redis caching for query results to avoid
redundant LLM calls for repeated questions on the same website.

Falls back gracefully when Redis is unavailable — the app
continues to work, just without caching.
"""

import hashlib
import json
import logging
from typing import Optional

import redis.asyncio as aioredis

from app.config import settings

logger = logging.getLogger(__name__)


class CacheService:
    """
    Async Redis cache for WebGPT query results.

    Cache keys are derived from the website URL + question text,
    ensuring identical queries hit the cache.
    """

    def __init__(self):
        self._redis: Optional[aioredis.Redis] = None
        self._available: bool = False

    async def connect(self) -> bool:
        """Establish connection to Redis. Returns True if successful."""
        try:
            self._redis = aioredis.from_url(
                settings.REDIS_URL,
                decode_responses=True,
                socket_connect_timeout=5,
            )
            await self._redis.ping()
            self._available = True
            logger.info(f"Redis connected at {settings.REDIS_URL}")
            return True
        except Exception as e:
            logger.warning(f"Redis unavailable ({e}). Caching disabled.")
            self._available = False
            self._redis = None
            return False

    async def disconnect(self) -> None:
        """Close the Redis connection."""
        if self._redis:
            await self._redis.close()
            self._redis = None
            self._available = False
            logger.info("Redis disconnected")

    @property
    def is_available(self) -> bool:
        return self._available and self._redis is not None

    @staticmethod
    def _cache_key(url: str, question: str) -> str:
        """Generate a deterministic cache key from URL + question."""
        raw = f"{url.strip().lower()}::{question.strip().lower()}"
        digest = hashlib.sha256(raw.encode()).hexdigest()[:24]
        return f"webgpt:query:{digest}"

    async def get_cached_answer(self, url: str, question: str) -> Optional[dict]:
        """
        Look up a cached query result.

        Returns the cached dict (answer, sources) or None on miss / error.
        """
        if not self.is_available:
            return None
        try:
            key = self._cache_key(url, question)
            data = await self._redis.get(key)  # type: ignore[union-attr]
            if data:
                logger.debug(f"Cache HIT for key {key}")
                return json.loads(data)
            return None
        except Exception as e:
            logger.warning(f"Cache read error: {e}")
            return None

    async def cache_answer(
        self, url: str, question: str, result: dict
    ) -> None:
        """Store a query result in cache with TTL."""
        if not self.is_available:
            return
        try:
            key = self._cache_key(url, question)
            await self._redis.set(  # type: ignore[union-attr]
                key,
                json.dumps(result),
                ex=settings.CACHE_TTL,
            )
            logger.debug(f"Cache SET for key {key} (TTL={settings.CACHE_TTL}s)")
        except Exception as e:
            logger.warning(f"Cache write error: {e}")

    async def invalidate_website(self, url: str) -> int:
        """
        Invalidate all cached answers for a given website URL.

        Since cache keys include the URL, we scan for matching keys.
        Returns the number of keys deleted.
        """
        if not self.is_available:
            return 0
        try:
            # We can't easily scan by URL since key is a hash.
            # Instead, on re-crawl we just let old entries expire naturally.
            # For explicit invalidation, store a set of keys per URL.
            # For now, this is a no-op placeholder.
            logger.debug(f"Cache invalidation requested for {url} (expires via TTL)")
            return 0
        except Exception as e:
            logger.warning(f"Cache invalidation error: {e}")
            return 0


# Singleton instance
cache_service = CacheService()
