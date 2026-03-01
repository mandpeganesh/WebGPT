"""
Text Chunking Service
---------------------
Splits crawled page content into smaller, overlapping chunks
suitable for embedding and retrieval.
"""

import logging
from typing import Optional

import tiktoken

from app.config import settings

logger = logging.getLogger(__name__)


class TextChunk:
    """Represents a chunk of text with metadata."""

    def __init__(self, text: str, source_url: str, page_title: str, chunk_index: int):
        self.text = text
        self.source_url = source_url
        self.page_title = page_title
        self.chunk_index = chunk_index

    @property
    def metadata(self) -> dict:
        return {
            "source_url": self.source_url,
            "page_title": self.page_title,
            "chunk_index": self.chunk_index,
        }

    def __repr__(self) -> str:
        return (
            f"TextChunk(source={self.source_url!r}, "
            f"index={self.chunk_index}, len={len(self.text)})"
        )


class TextChunker:
    """
    Splits text into chunks of a target token size with overlap.
    Uses tiktoken for accurate token counting aligned with
    OpenAI models.
    """

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        model: Optional[str] = None,
    ):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

        # Try model-based encoding first; fall back to cl100k_base
        # which covers GPT-3.5, GPT-4, and newer models.
        try:
            self.encoding = tiktoken.encoding_for_model(model or settings.LLM_MODEL)
        except KeyError:
            logger.warning(
                f"tiktoken has no mapping for model '{model or settings.LLM_MODEL}', "
                f"falling back to 'cl100k_base' encoding."
            )
            self.encoding = tiktoken.get_encoding("cl100k_base")

    def chunk_text(
        self, text: str, source_url: str, page_title: str
    ) -> list[TextChunk]:
        """
        Split a text into overlapping chunks.

        The chunking strategy:
        1. Split text into paragraphs (double newline separated).
        2. Greedily accumulate paragraphs until the token limit is reached.
        3. Create a chunk and step back by `chunk_overlap` tokens for context.
        """
        if not text or not text.strip():
            return []

        paragraphs = self._split_into_paragraphs(text)
        chunks: list[TextChunk] = []
        current_tokens: list[int] = []
        chunk_index = 0

        for paragraph in paragraphs:
            para_tokens = self.encoding.encode(paragraph)

            # If a single paragraph exceeds chunk_size, split it further
            if len(para_tokens) > self.chunk_size:
                # Flush current buffer first
                if current_tokens:
                    chunk_text = self.encoding.decode(current_tokens)
                    chunks.append(TextChunk(
                        text=chunk_text.strip(),
                        source_url=source_url,
                        page_title=page_title,
                        chunk_index=chunk_index,
                    ))
                    chunk_index += 1
                    current_tokens = []

                # Split the large paragraph into fixed-size chunks
                for i in range(0, len(para_tokens), self.chunk_size - self.chunk_overlap):
                    token_slice = para_tokens[i:i + self.chunk_size]
                    chunk_text = self.encoding.decode(token_slice)
                    chunks.append(TextChunk(
                        text=chunk_text.strip(),
                        source_url=source_url,
                        page_title=page_title,
                        chunk_index=chunk_index,
                    ))
                    chunk_index += 1
                continue

            # Check if adding this paragraph exceeds the limit
            if len(current_tokens) + len(para_tokens) > self.chunk_size:
                # Save current chunk
                chunk_text = self.encoding.decode(current_tokens)
                chunks.append(TextChunk(
                    text=chunk_text.strip(),
                    source_url=source_url,
                    page_title=page_title,
                    chunk_index=chunk_index,
                ))
                chunk_index += 1

                # Keep overlap tokens for context continuity
                if self.chunk_overlap > 0 and len(current_tokens) > self.chunk_overlap:
                    current_tokens = current_tokens[-self.chunk_overlap:]
                else:
                    current_tokens = []

            current_tokens.extend(para_tokens)

        # Don't forget the last chunk
        if current_tokens:
            chunk_text = self.encoding.decode(current_tokens)
            if chunk_text.strip():
                chunks.append(TextChunk(
                    text=chunk_text.strip(),
                    source_url=source_url,
                    page_title=page_title,
                    chunk_index=chunk_index,
                ))

        logger.info(
            f"Chunked content from {source_url}: "
            f"{len(chunks)} chunks created"
        )
        return chunks

    @staticmethod
    def _split_into_paragraphs(text: str) -> list[str]:
        """Split text into paragraphs on double newlines, filtering empty ones."""
        paragraphs = text.split("\n\n")
        return [p.strip() for p in paragraphs if p.strip()]
