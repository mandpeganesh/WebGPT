"""
API Routes
----------
Defines all REST API endpoints for the WebGPT application.

Features:
  - Async crawling with background jobs
  - Redis caching for query results
  - Session-based chat history
  - Rate limiting via slowapi
"""

import asyncio
import logging
from urllib.parse import urlparse

from fastapi import APIRouter, HTTPException, Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.config import settings
from app.models.schemas import (
    CrawlRequest,
    CrawlResponse,
    CrawlStatus,
    ErrorResponse,
    JobStatusResponse,
    QueryRequest,
    QueryResponse,
    RecentChatsResponse,
    SessionResponse,
    ChatMessage,
)
from app.services.cache import cache_service
from app.services.chat_manager import chat_manager
from app.services.chunker import TextChunker
from app.services.crawler import AsyncWebCrawler
from app.services.job_manager import job_manager
from app.services.llm import LLMService
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

router = APIRouter()

# Initialize services
vector_store = VectorStore()
chunker = TextChunker()
llm_service = LLMService()

# Rate limiter — uses the same instance attached to app.state in main.py
limiter = Limiter(key_func=get_remote_address)


def _normalize_base_url(url: str) -> str:
    """Extract and normalize the base URL for consistent collection naming."""
    parsed = urlparse(str(url))
    base = f"{parsed.scheme}://{parsed.netloc}"
    path = parsed.path.rstrip("/")
    if path:
        base += path
    return base


# ---------------------------------------------------------------------------
# Background crawl task
# ---------------------------------------------------------------------------

async def _run_crawl_job(job_id: str, url: str, base_url: str, max_pages: int | None):
    """Execute a crawl job in the background."""
    job_manager.mark_started(job_id)

    try:
        crawler = AsyncWebCrawler(
            max_pages=max_pages,
            concurrency=settings.CRAWL_CONCURRENCY,
        )
        pages = await crawler.crawl(url)

        if not pages:
            job_manager.mark_failed(
                job_id,
                f"Could not extract any content from {url}. "
                f"The site may be empty, blocked, or use JavaScript rendering.",
            )
            return

        # Chunk the content
        all_chunks = []
        for page in pages:
            chunks = chunker.chunk_text(
                text=page.content,
                source_url=page.url,
                page_title=page.title,
            )
            all_chunks.extend(chunks)

        if not all_chunks:
            job_manager.mark_failed(job_id, "Crawled pages produced no usable text chunks.")
            return

        # Embed and store
        chunks_stored = vector_store.store_chunks(base_url, all_chunks)

        job_manager.mark_completed(job_id, pages_crawled=len(pages), chunks_created=chunks_stored)

    except Exception as e:
        logger.error(f"Background crawl failed for {url}: {e}", exc_info=True)
        job_manager.mark_failed(job_id, str(e))


# ---------------------------------------------------------------------------
# Crawl Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/crawl",
    response_model=CrawlResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Crawl a website",
    description=(
        "Start crawling a website. Returns immediately with a job_id "
        "while the crawl runs in the background."
    ),
)
async def crawl_website(request: CrawlRequest, req: Request):
    """Start a background crawl job for a website."""
    url = str(request.url)
    base_url = _normalize_base_url(url)

    logger.info(f"Received crawl request for: {url}")

    # Check if there's already an active crawl for this URL
    active = job_manager.get_active_jobs()
    for j in active:
        if j.url == base_url:
            return CrawlResponse(
                status=CrawlStatus.IN_PROGRESS,
                message=f"A crawl is already in progress for this website.",
                url=base_url,
                job_id=j.job_id,
            )

    # Create job and launch background task
    job = job_manager.create_job(url=base_url, max_pages=request.max_pages)
    task = asyncio.create_task(
        _run_crawl_job(job.job_id, url, base_url, request.max_pages)
    )
    job_manager.set_task(job.job_id, task)

    return CrawlResponse(
        status=CrawlStatus.PENDING,
        message="Crawl job started. Use /api/jobs/{job_id} to check progress.",
        url=base_url,
        job_id=job.job_id,
    )


@router.get(
    "/jobs/{job_id}",
    response_model=JobStatusResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Check crawl job status",
)
async def get_job_status(job_id: str):
    """Get the status of a background crawl job."""
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    return JobStatusResponse(**job.to_dict())


@router.get(
    "/jobs",
    summary="List all crawl jobs",
)
async def list_jobs():
    """Return all crawl jobs."""
    jobs = job_manager.get_all_jobs()
    return {"jobs": [j.to_dict() for j in jobs], "count": len(jobs)}


# ---------------------------------------------------------------------------
# Query Endpoint
# ---------------------------------------------------------------------------

@router.post(
    "/query",
    response_model=QueryResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
    summary="Ask a question about a crawled website",
    description=(
        "Ask a question and get an AI-generated answer based on "
        "the content of a previously crawled website. Supports "
        "session-based chat history."
    ),
)
async def query_website(request: QueryRequest, req: Request):
    """Query a crawled website with optional session/chat history."""
    base_url = _normalize_base_url(request.url)

    logger.info(f"Received query for {base_url}: '{request.question[:80]}'")

    # Check if the website has been indexed
    if not vector_store.website_exists(base_url):
        raise HTTPException(
            status_code=404,
            detail=f"Website '{base_url}' has not been crawled yet. "
                   f"Please use the /crawl endpoint first.",
        )

    # Check cache first
    cached = await cache_service.get_cached_answer(base_url, request.question)
    if cached:
        logger.info("Returning cached answer")
        # Still record in session if applicable
        session_id = request.session_id
        if session_id:
            await chat_manager.add_message(session_id, "user", request.question)
            await chat_manager.add_message(
                session_id, "assistant", cached["answer"], cached.get("sources", [])
            )
        return QueryResponse(
            answer=cached["answer"],
            source_url=base_url,
            sources=cached.get("sources", []),
            session_id=session_id,
            cached=True,
        )

    try:
        # Manage session
        session_id = request.session_id
        chat_history: list[dict] = []

        if session_id:
            # Validate session exists
            session = await chat_manager.get_session(session_id)
            if session is None:
                # Session expired or invalid — create a new one
                session_id = await chat_manager.create_session(base_url)
            else:
                chat_history = await chat_manager.get_chat_history(session_id, last_n=6)
        else:
            # Create a new session automatically
            session_id = await chat_manager.create_session(base_url)

        # Record user message
        await chat_manager.add_message(session_id, "user", request.question)

        # Retrieve relevant chunks
        relevant_chunks = vector_store.query(
            base_url=base_url,
            query_text=request.question,
        )

        # Generate answer with LLM (with chat history for context)
        result = llm_service.generate_answer(
            question=request.question,
            context_chunks=relevant_chunks,
            source_url=base_url,
            chat_history=chat_history if chat_history else None,
        )

        # Record assistant message
        await chat_manager.add_message(
            session_id, "assistant", result["answer"], result["sources"]
        )

        # Cache the result
        await cache_service.cache_answer(base_url, request.question, result)

        return QueryResponse(
            answer=result["answer"],
            source_url=base_url,
            sources=result["sources"],
            session_id=session_id,
            cached=False,
        )

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Query failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while processing your query: {str(e)}",
        )


# ---------------------------------------------------------------------------
# Session / Chat History Endpoints
# ---------------------------------------------------------------------------

@router.get(
    "/sessions/recent",
    response_model=RecentChatsResponse,
    summary="List recent chat sessions",
)
async def recent_sessions(limit: int = 10):
    """Return the most recent chat sessions."""
    sessions_data = await chat_manager.get_recent_sessions(limit=limit)
    # Convert raw dicts to SessionResponse format
    sessions = []
    for s in sessions_data:
        sessions.append(SessionResponse(
            session_id=s["session_id"],
            url=s["url"],
            messages=[],
            created_at=s.get("created_at"),
        ))
    return RecentChatsResponse(sessions=sessions)


@router.get(
    "/sessions/{session_id}",
    response_model=SessionResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Get session with chat history",
)
async def get_session(session_id: str):
    """Return a session with its full chat history."""
    session = await chat_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    messages = [
        ChatMessage(
            role=m["role"],
            content=m["content"],
            timestamp=m.get("timestamp"),
            sources=m.get("sources", []),
        )
        for m in session.get("messages", [])
    ]

    return SessionResponse(
        session_id=session["session_id"],
        url=session["url"],
        messages=messages,
        created_at=session.get("created_at"),
    )


@router.delete(
    "/sessions/{session_id}",
    summary="Delete a chat session",
)
async def delete_session(session_id: str):
    """Delete a chat session."""
    deleted = await chat_manager.delete_session(session_id)
    if deleted:
        return {"message": f"Session '{session_id}' deleted."}
    raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")


# ---------------------------------------------------------------------------
# Status / Info Endpoints
# ---------------------------------------------------------------------------

@router.get(
    "/status",
    summary="System status",
    description="Check the health and status of the WebGPT system.",
)
async def get_status():
    """Return system status and statistics."""
    try:
        websites = vector_store.get_indexed_websites()
        total_chunks = vector_store.get_total_chunks()
        active = job_manager.get_active_jobs()
        all_jobs = job_manager.get_all_jobs()

        return {
            "status": "healthy",
            "websites_indexed": len(websites),
            "total_chunks": total_chunks,
            "active_jobs": len(active),
            "redis_connected": cache_service.is_available,
            "redis_url": settings.REDIS_URL if cache_service.is_available else None,
            "cache_ttl": settings.CACHE_TTL,
            "jobs": [j.to_dict() for j in all_jobs],
            "websites": websites,
        }
    except Exception as e:
        logger.error(f"Status check failed: {e}")
        raise HTTPException(status_code=500, detail="System health check failed.")


@router.get(
    "/websites",
    summary="List indexed websites",
    description="Get a list of all websites that have been crawled and indexed.",
)
async def list_websites():
    """Return a list of all indexed websites."""
    try:
        websites = vector_store.get_indexed_websites()
        return {"websites": websites, "count": len(websites)}
    except Exception as e:
        logger.error(f"Failed to list websites: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/websites/chunks",
    summary="List chunks for a website",
    description="Return chunk previews for a specific indexed website.",
)
async def list_website_chunks(url: str, limit: int = 50, offset: int = 0):
    """Return paginated chunk previews for a website."""
    base_url = _normalize_base_url(url)

    try:
        info = vector_store.get_collection_info(base_url)
        if not info:
            raise HTTPException(
                status_code=404,
                detail=f"No indexed data found for {base_url}",
            )

        chunks = vector_store.get_chunks_for_website(
            base_url, limit=min(limit, 100), offset=offset
        )

        return {
            "base_url": base_url,
            "total_chunks": info["chunk_count"],
            "offset": offset,
            "limit": limit,
            "returned": len(chunks),
            "chunks": chunks,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to list chunks: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete(
    "/websites",
    summary="Delete an indexed website",
    description="Remove a crawled website from the vector database.",
)
async def delete_website(url: str):
    """Delete a website's indexed data."""
    base_url = _normalize_base_url(url)
    deleted = vector_store.delete_website(base_url)

    if deleted:
        # Invalidate cache for this website
        await cache_service.invalidate_website(base_url)
        return {"message": f"Successfully deleted data for {base_url}"}
    else:
        raise HTTPException(
            status_code=404,
            detail=f"No indexed data found for {base_url}",
        )
