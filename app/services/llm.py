"""
LLM Service
------------
Handles interaction with OpenAI's chat completion API to generate
answers based on retrieved context (RAG pattern).

Enforces MAX_CONTEXT_TOKENS to prevent exceeding model context
windows with overly large retrieved contexts.
"""

import logging
from typing import Optional

import tiktoken
from openai import OpenAI

from app.config import settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the content of a specific website. 

IMPORTANT RULES:
1. Only answer based on the provided context from the website.
2. If the context does not contain enough information to answer the question, say so clearly.
3. Do not make up information that is not in the provided context.
4. When possible, reference which part of the website the information comes from.
5. Be concise but thorough in your answers.
6. If the question is not related to the website content, politely redirect the user."""


def _get_encoding() -> tiktoken.Encoding:
    """Get a tiktoken encoding, falling back to cl100k_base."""
    try:
        return tiktoken.encoding_for_model(settings.LLM_MODEL)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


class LLMService:
    """
    Generates answers to user queries using OpenAI's chat completion
    with context retrieved from the vector store (RAG).
    """

    def __init__(self, model: Optional[str] = None):
        self.model = model or settings.LLM_MODEL
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self._encoding = _get_encoding()

    def _count_tokens(self, text: str) -> int:
        """Return the token count for a piece of text."""
        return len(self._encoding.encode(text))

    def _truncate_context(self, context_parts: list[str]) -> list[str]:
        """
        Truncate context parts so total tokens stay within
        MAX_CONTEXT_TOKENS. Drops the last (least relevant) parts first.
        """
        max_tokens = settings.MAX_CONTEXT_TOKENS
        kept: list[str] = []
        total = 0

        for part in context_parts:
            part_tokens = self._count_tokens(part)
            if total + part_tokens > max_tokens:
                # Try to fit a truncated version of this part
                remaining = max_tokens - total
                if remaining > 100:  # Only worth including if >100 tokens
                    tokens = self._encoding.encode(part)[:remaining]
                    kept.append(self._encoding.decode(tokens))
                break
            kept.append(part)
            total += part_tokens

        return kept

    def generate_answer(
        self,
        question: str,
        context_chunks: list[dict],
        source_url: str,
        chat_history: Optional[list[dict]] = None,
    ) -> dict:
        """
        Generate an answer using the retrieved context chunks.

        Args:
            question: The user's question.
            context_chunks: List of relevant chunks from vector search.
            source_url: The base URL of the website.
            chat_history: Optional prior messages for conversational context.

        Returns:
            Dict with 'answer' and 'sources' keys.
        """
        if not context_chunks:
            return {
                "answer": (
                    "I couldn't find any relevant information on this website "
                    "to answer your question. The website may not contain "
                    "information about this topic."
                ),
                "sources": [],
            }

        # Build context string from retrieved chunks
        context_parts: list[str] = []
        sources: set[str] = set()
        for i, chunk in enumerate(context_chunks, 1):
            page_title = chunk["metadata"].get("page_title", "")
            page_url = chunk["metadata"].get("source_url", "")
            sources.add(page_url)

            header = f"[Source {i}: {page_title}]" if page_title else f"[Source {i}]"
            context_parts.append(f"{header}\n{chunk['text']}")

        # Enforce MAX_CONTEXT_TOKENS
        context_parts = self._truncate_context(context_parts)
        context_text = "\n\n---\n\n".join(context_parts)

        # Build the user message with context
        user_message = (
            f"Based on the following content from the website {source_url}, "
            f"please answer the question.\n\n"
            f"WEBSITE CONTENT:\n{context_text}\n\n"
            f"QUESTION: {question}\n\n"
            f"Please provide a clear and accurate answer based only on the "
            f"above website content."
        )

        # Build messages list
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Include chat history for conversational context (last few turns)
        if chat_history:
            # Only include the last 6 messages (3 turns) to save tokens
            recent = chat_history[-6:]
            for msg in recent:
                messages.append({
                    "role": msg["role"],
                    "content": msg["content"],
                })

        messages.append({"role": "user", "content": user_message})

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.3,
                max_tokens=1000,
            )

            answer = response.choices[0].message.content
            if answer:
                answer = answer.strip()
            else:
                answer = "I was unable to generate a response. Please try again."

            logger.info(
                f"Generated answer for question: '{question[:50]}...' "
                f"using {len(context_chunks)} context chunks"
            )

            return {
                "answer": answer,
                "sources": list(sources),
            }

        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            raise RuntimeError(f"Failed to generate answer: {e}")
