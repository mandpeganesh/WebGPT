"""
Chat / Session Manager
----------------------
Manages chat sessions and message history, stored in Redis
when available, with an in-memory fallback.

Each session is tied to a website URL and contains a list of
user/assistant message pairs.
"""

import json
import logging
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Optional

import redis.asyncio as aioredis

from app.config import settings

logger = logging.getLogger(__name__)


class ChatManager:
    """
    Manages chat sessions with message history.

    Storage strategy:
      - When Redis is available: sessions stored as Redis hashes
        with TTL for automatic expiry.
      - Fallback: in-memory OrderedDict with LRU eviction.
    """

    REDIS_PREFIX = "webgpt:session:"

    def __init__(self):
        self._redis: Optional[aioredis.Redis] = None
        # In-memory fallback (LRU via OrderedDict)
        self._memory: OrderedDict[str, dict] = OrderedDict()
        self._max_memory_sessions: int = 100

    def set_redis(self, redis_client: Optional[aioredis.Redis]) -> None:
        """Inject the shared Redis connection."""
        self._redis = redis_client

    @property
    def _use_redis(self) -> bool:
        return self._redis is not None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def create_session(self, url: str) -> str:
        """Create a new chat session for a website, return session_id."""
        session_id = uuid.uuid4().hex[:16]
        session_data = {
            "session_id": session_id,
            "url": url,
            "messages": [],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        if self._use_redis:
            key = self.REDIS_PREFIX + session_id
            await self._redis.set(  # type: ignore[union-attr]
                key,
                json.dumps(session_data),
                ex=settings.SESSION_TTL,
            )
        else:
            self._memory_put(session_id, session_data)

        logger.info(f"Created session {session_id} for {url}")
        return session_id

    async def get_session(self, session_id: str) -> Optional[dict]:
        """Retrieve a session by ID."""
        if self._use_redis:
            key = self.REDIS_PREFIX + session_id
            raw = await self._redis.get(key)  # type: ignore[union-attr]
            if raw:
                return json.loads(raw)
            return None
        else:
            data = self._memory.get(session_id)
            if data:
                # Move to end (LRU touch)
                self._memory.move_to_end(session_id)
            return data

    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        sources: Optional[list[str]] = None,
    ) -> bool:
        """Append a message to a session. Returns False if session not found."""
        session = await self.get_session(session_id)
        if session is None:
            return False

        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sources": sources or [],
        }
        session["messages"].append(message)

        # Trim history to max length
        if len(session["messages"]) > settings.MAX_CHAT_HISTORY:
            session["messages"] = session["messages"][-settings.MAX_CHAT_HISTORY :]

        if self._use_redis:
            key = self.REDIS_PREFIX + session_id
            await self._redis.set(  # type: ignore[union-attr]
                key,
                json.dumps(session),
                ex=settings.SESSION_TTL,
            )
        else:
            self._memory_put(session_id, session)

        return True

    async def get_chat_history(
        self, session_id: str, last_n: Optional[int] = None
    ) -> list[dict]:
        """Return the message list for a session (optionally last N)."""
        session = await self.get_session(session_id)
        if session is None:
            return []
        messages = session.get("messages", [])
        if last_n:
            return messages[-last_n:]
        return messages

    async def get_recent_sessions(self, limit: int = 10) -> list[dict]:
        """
        Return the most recent sessions (metadata only, no full message bodies).
        """
        if self._use_redis:
            sessions: list[dict] = []
            # Scan for session keys
            cursor = 0
            keys: list[str] = []
            while True:
                cursor, batch = await self._redis.scan(  # type: ignore[union-attr]
                    cursor, match=self.REDIS_PREFIX + "*", count=100
                )
                keys.extend(batch)
                if cursor == 0:
                    break

            # Fetch all sessions
            for key in keys:
                raw = await self._redis.get(key)  # type: ignore[union-attr]
                if raw:
                    data = json.loads(raw)
                    sessions.append({
                        "session_id": data["session_id"],
                        "url": data["url"],
                        "message_count": len(data.get("messages", [])),
                        "created_at": data.get("created_at"),
                    })

            # Sort by created_at descending
            sessions.sort(key=lambda s: s.get("created_at", ""), reverse=True)
            return sessions[:limit]
        else:
            # In-memory: return from OrderedDict (already ordered by access)
            result = []
            for sid in reversed(self._memory):
                data = self._memory[sid]
                result.append({
                    "session_id": data["session_id"],
                    "url": data["url"],
                    "message_count": len(data.get("messages", [])),
                    "created_at": data.get("created_at"),
                })
                if len(result) >= limit:
                    break
            return result

    async def delete_session(self, session_id: str) -> bool:
        """Delete a session."""
        if self._use_redis:
            key = self.REDIS_PREFIX + session_id
            deleted = await self._redis.delete(key)  # type: ignore[union-attr]
            return deleted > 0
        else:
            if session_id in self._memory:
                del self._memory[session_id]
                return True
            return False

    # ------------------------------------------------------------------
    # In-memory helpers
    # ------------------------------------------------------------------

    def _memory_put(self, session_id: str, data: dict) -> None:
        """Store in memory with LRU eviction."""
        if session_id in self._memory:
            self._memory.move_to_end(session_id)
        self._memory[session_id] = data
        # Evict oldest if over limit
        while len(self._memory) > self._max_memory_sessions:
            self._memory.popitem(last=False)


# Singleton instance
chat_manager = ChatManager()
