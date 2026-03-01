"""
Vector Store Service
--------------------
Manages ChromaDB collections for storing and retrieving
document embeddings.
"""

import hashlib
import logging
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings
from app.services.chunker import TextChunk
from app.services.embedder import Embedder

logger = logging.getLogger(__name__)


def _url_to_collection_name(url: str) -> str:
    """
    Convert a URL to a valid ChromaDB collection name.

    ChromaDB collection names must be 3-63 characters, start and end
    with alphanumeric, and contain only alphanumeric, underscores, or hyphens.
    """
    url_hash = hashlib.md5(url.encode()).hexdigest()[:12]
    # Extract domain and clean it
    from urllib.parse import urlparse
    parsed = urlparse(url)
    domain = parsed.netloc.replace(".", "_").replace(":", "_")
    # Ensure valid name
    name = f"web_{domain}_{url_hash}"
    # Truncate to 63 chars max
    name = name[:63]
    # Ensure it starts and ends with alphanumeric
    name = name.strip("_-")
    return name


class VectorStore:
    """
    Manages ChromaDB for storing and querying document embeddings.

    Each crawled website gets its own ChromaDB collection, keyed
    by a hash of the base URL.
    """

    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIR,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.embedder = Embedder()
        logger.info(f"ChromaDB initialized at {settings.CHROMA_PERSIST_DIR}")

    def store_chunks(self, base_url: str, chunks: list[TextChunk]) -> int:
        """
        Store text chunks with their embeddings in ChromaDB.

        Args:
            base_url: The base URL of the crawled website.
            chunks: List of TextChunk objects to store.

        Returns:
            Number of chunks stored.
        """
        if not chunks:
            return 0

        collection_name = _url_to_collection_name(base_url)

        # Delete existing collection for this URL (re-crawl replaces old data)
        try:
            self.client.delete_collection(name=collection_name)
            logger.info(f"Deleted existing collection: {collection_name}")
        except Exception:
            pass  # Collection didn't exist

        collection = self.client.create_collection(
            name=collection_name,
            metadata={"base_url": base_url},
        )

        # Prepare data for ChromaDB
        texts = [chunk.text for chunk in chunks]
        ids = [f"{collection_name}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [chunk.metadata for chunk in chunks]

        # Generate embeddings
        logger.info(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = self.embedder.embed_texts(texts)

        # Add to ChromaDB in batches
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            end = min(i + batch_size, len(chunks))
            collection.add(
                ids=ids[i:end],
                documents=texts[i:end],
                embeddings=embeddings[i:end],
                metadatas=metadatas[i:end],
            )

        logger.info(
            f"Stored {len(chunks)} chunks in collection '{collection_name}'"
        )
        return len(chunks)

    def query(
        self,
        base_url: str,
        query_text: str,
        top_k: Optional[int] = None,
    ) -> list[dict]:
        """
        Query the vector store for relevant chunks.

        Args:
            base_url: The base URL of the website to search.
            query_text: The user's question.
            top_k: Number of results to return.

        Returns:
            List of dicts with 'text', 'metadata', and 'distance' keys.
        """
        top_k = top_k or settings.TOP_K_RESULTS
        collection_name = _url_to_collection_name(base_url)

        try:
            collection = self.client.get_collection(name=collection_name)
        except Exception:
            logger.error(f"Collection not found for URL: {base_url}")
            raise ValueError(
                f"Website '{base_url}' has not been crawled yet. "
                f"Please crawl it first."
            )

        # Embed the query
        query_embedding = self.embedder.embed_query(query_text)

        # Search ChromaDB
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        # Format results
        formatted = []
        if results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                formatted.append({
                    "text": doc,
                    "metadata": meta,
                    "distance": dist,
                })

        logger.info(
            f"Query returned {len(formatted)} results from '{collection_name}'"
        )
        return formatted

    def get_indexed_websites(self) -> list[dict]:
        """Return a list of all indexed websites."""
        collections = self.client.list_collections()
        websites = []
        for col in collections:
            metadata = col.metadata or {}
            websites.append({
                "collection_name": col.name,
                "base_url": metadata.get("base_url", "unknown"),
                "chunk_count": col.count(),
            })
        return websites

    def get_total_chunks(self) -> int:
        """Return total number of chunks across all collections."""
        collections = self.client.list_collections()
        return sum(col.count() for col in collections)

    def website_exists(self, base_url: str) -> bool:
        """Check if a website has been indexed."""
        collection_name = _url_to_collection_name(base_url)
        try:
            self.client.get_collection(name=collection_name)
            return True
        except Exception:
            return False

    def get_chunks_for_website(self, base_url: str, limit: int = 50, offset: int = 0) -> list[dict]:
        """
        Return chunks stored for a specific website with preview text.

        Args:
            base_url: The base URL of the website.
            limit: Max number of chunks to return.
            offset: Number of chunks to skip for pagination.

        Returns:
            List of dicts with 'id', 'text_preview', 'metadata', and 'index'.
        """
        collection_name = _url_to_collection_name(base_url)
        try:
            collection = self.client.get_collection(name=collection_name)
        except Exception:
            return []

        total = collection.count()
        if offset >= total:
            return []

        # ChromaDB get() returns all items; we slice manually
        results = collection.get(
            limit=limit,
            offset=offset,
            include=["documents", "metadatas"],
        )

        chunks = []
        if results["ids"]:
            for i, (doc_id, doc, meta) in enumerate(zip(
                results["ids"],
                results["documents"] or [],
                results["metadatas"] or [],
            )):
                preview = doc[:200] + "..." if doc and len(doc) > 200 else (doc or "")
                chunks.append({
                    "id": doc_id,
                    "index": offset + i,
                    "text_preview": preview,
                    "full_text": doc or "",
                    "metadata": meta or {},
                    "char_count": len(doc) if doc else 0,
                })

        return chunks

    def get_collection_info(self, base_url: str) -> dict | None:
        """Return info about a specific website's collection."""
        collection_name = _url_to_collection_name(base_url)
        try:
            collection = self.client.get_collection(name=collection_name)
            return {
                "collection_name": collection_name,
                "base_url": base_url,
                "chunk_count": collection.count(),
            }
        except Exception:
            return None

    def delete_website(self, base_url: str) -> bool:
        """Delete a website's collection from the store."""
        collection_name = _url_to_collection_name(base_url)
        try:
            self.client.delete_collection(name=collection_name)
            logger.info(f"Deleted collection for {base_url}")
            return True
        except Exception:
            return False
