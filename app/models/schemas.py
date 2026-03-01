from pydantic import BaseModel, HttpUrl, Field
from typing import Optional
from enum import Enum
from datetime import datetime


class CrawlStatus(str, Enum):
    """Status of a crawl job."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


# ---------- Request Models ----------

class CrawlRequest(BaseModel):
    """Request body to start crawling a website."""
    url: HttpUrl = Field(..., description="The URL of the website to crawl")
    max_pages: Optional[int] = Field(
        None,
        ge=1,
        le=200,
        description="Maximum number of pages to crawl (defaults to server config)",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"url": "https://example.com", "max_pages": 10}
            ]
        }
    }


class QueryRequest(BaseModel):
    """Request body to ask a question about a crawled website."""
    url: str = Field(..., description="The base URL of the previously crawled website")
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="The question to ask about the website content",
    )
    session_id: Optional[str] = Field(
        None,
        description="Session ID for chat history continuity",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "url": "https://example.com",
                    "question": "What services does this company offer?",
                    "session_id": None,
                }
            ]
        }
    }


# ---------- Response Models ----------

class CrawlResponse(BaseModel):
    """Response after initiating a crawl."""
    status: CrawlStatus
    message: str
    url: str
    pages_crawled: int = 0
    chunks_created: int = 0
    job_id: Optional[str] = None


class QueryResponse(BaseModel):
    """Response to a user query."""
    answer: str
    source_url: str
    sources: list[str] = Field(
        default_factory=list,
        description="List of source page URLs used to generate the answer",
    )
    session_id: Optional[str] = None
    cached: bool = False


class StatusResponse(BaseModel):
    """Response for health/status check."""
    status: str
    websites_indexed: int
    total_chunks: int
    active_jobs: int = 0
    redis_connected: bool = False


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    detail: Optional[str] = None


# ---------- Job Models ----------

class JobStatusResponse(BaseModel):
    """Response for a background crawl job's status."""
    job_id: str
    status: CrawlStatus
    url: str
    pages_crawled: int = 0
    chunks_created: int = 0
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    error: Optional[str] = None


# ---------- Session / Chat Models ----------

class ChatMessage(BaseModel):
    """A single message in a chat session."""
    role: str = Field(..., description="'user' or 'assistant'")
    content: str
    timestamp: Optional[str] = None
    sources: list[str] = Field(default_factory=list)


class SessionResponse(BaseModel):
    """Response for session info."""
    session_id: str
    url: str
    messages: list[ChatMessage] = Field(default_factory=list)
    created_at: Optional[str] = None


class RecentChatsResponse(BaseModel):
    """Response for listing recent chat sessions."""
    sessions: list[SessionResponse] = Field(default_factory=list)
