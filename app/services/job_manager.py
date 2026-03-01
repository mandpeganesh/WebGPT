"""
Background Job Manager
----------------------
Tracks background crawl jobs in-memory with async support.
Allows the /crawl endpoint to return immediately with a job_id
while the crawl runs in the background.
"""

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

from app.models.schemas import CrawlStatus

logger = logging.getLogger(__name__)


class CrawlJob:
    """Represents a single background crawl job."""

    def __init__(self, url: str, max_pages: Optional[int] = None):
        self.job_id: str = uuid.uuid4().hex[:12]
        self.url: str = url
        self.max_pages: Optional[int] = max_pages
        self.status: CrawlStatus = CrawlStatus.PENDING
        self.pages_crawled: int = 0
        self.chunks_created: int = 0
        self.started_at: Optional[datetime] = None
        self.completed_at: Optional[datetime] = None
        self.error: Optional[str] = None
        self._task: Optional[asyncio.Task] = None

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "url": self.url,
            "status": self.status.value,
            "pages_crawled": self.pages_crawled,
            "chunks_created": self.chunks_created,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "error": self.error,
        }


class JobManager:
    """
    In-memory job manager for background crawl tasks.

    Stores jobs in a dict keyed by job_id. Provides methods to
    create, start, update, and query jobs.
    """

    def __init__(self):
        self._jobs: dict[str, CrawlJob] = {}

    def create_job(self, url: str, max_pages: Optional[int] = None) -> CrawlJob:
        """Create a new crawl job and register it."""
        job = CrawlJob(url=url, max_pages=max_pages)
        self._jobs[job.job_id] = job
        logger.info(f"Created job {job.job_id} for {url}")
        return job

    def get_job(self, job_id: str) -> Optional[CrawlJob]:
        """Retrieve a job by its ID."""
        return self._jobs.get(job_id)

    def get_all_jobs(self) -> list[CrawlJob]:
        """Return all jobs, most recent first."""
        return sorted(
            self._jobs.values(),
            key=lambda j: j.started_at or datetime.min.replace(tzinfo=timezone.utc),
            reverse=True,
        )

    def get_active_jobs(self) -> list[CrawlJob]:
        """Return jobs that are currently running."""
        return [
            j for j in self._jobs.values()
            if j.status in (CrawlStatus.PENDING, CrawlStatus.IN_PROGRESS)
        ]

    def mark_started(self, job_id: str) -> None:
        job = self._jobs.get(job_id)
        if job:
            job.status = CrawlStatus.IN_PROGRESS
            job.started_at = datetime.now(timezone.utc)

    def mark_completed(
        self, job_id: str, pages_crawled: int, chunks_created: int
    ) -> None:
        job = self._jobs.get(job_id)
        if job:
            job.status = CrawlStatus.COMPLETED
            job.pages_crawled = pages_crawled
            job.chunks_created = chunks_created
            job.completed_at = datetime.now(timezone.utc)
            logger.info(
                f"Job {job_id} completed: {pages_crawled} pages, "
                f"{chunks_created} chunks"
            )

    def mark_failed(self, job_id: str, error: str) -> None:
        job = self._jobs.get(job_id)
        if job:
            job.status = CrawlStatus.FAILED
            job.error = error
            job.completed_at = datetime.now(timezone.utc)
            logger.error(f"Job {job_id} failed: {error}")

    def set_task(self, job_id: str, task: asyncio.Task) -> None:
        """Attach an asyncio.Task to a job for lifecycle management."""
        job = self._jobs.get(job_id)
        if job:
            job._task = task

    def cleanup_old_jobs(self, max_age_seconds: int = 86400) -> int:
        """Remove completed/failed jobs older than max_age_seconds."""
        now = datetime.now(timezone.utc)
        to_remove = []
        for job_id, job in self._jobs.items():
            if job.completed_at:
                age = (now - job.completed_at).total_seconds()
                if age > max_age_seconds:
                    to_remove.append(job_id)
        for job_id in to_remove:
            del self._jobs[job_id]
        if to_remove:
            logger.info(f"Cleaned up {len(to_remove)} old jobs")
        return len(to_remove)


# Singleton instance
job_manager = JobManager()
