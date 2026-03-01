"""
Web Crawler Service (Async)
---------------------------
Asynchronously crawls a website starting from a given URL, follows
internal links via BFS, and extracts clean text content from each page.

Uses aiohttp for concurrent HTTP requests with a semaphore to limit
parallelism. Single-pass fetch+extract avoids the double-fetch bug
present in the synchronous version.
"""

import asyncio
import logging
from typing import Optional
from urllib.parse import urljoin, urlparse

import aiohttp
from bs4 import BeautifulSoup

from app.config import settings

logger = logging.getLogger(__name__)

# Tags that typically don't contain useful content
EXCLUDED_TAGS = {
    "script", "style", "nav", "footer", "header",
    "noscript", "iframe", "svg", "form", "button",
}

# File extensions to skip when discovering links
SKIP_EXTENSIONS = {
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg",
    ".css", ".js", ".zip", ".mp4", ".mp3", ".woff",
    ".woff2", ".ttf", ".eot", ".ico",
}

USER_AGENT = (
    "Mozilla/5.0 (compatible; WebGPTBot/1.0; "
    "+https://github.com/webgpt)"
)


class CrawledPage:
    """Represents a single crawled web page."""

    def __init__(self, url: str, title: str, content: str):
        self.url = url
        self.title = title
        self.content = content

    def __repr__(self) -> str:
        return f"CrawledPage(url={self.url!r}, title={self.title!r}, len={len(self.content)})"


class AsyncWebCrawler:
    """
    Asynchronously crawls a website by following internal links (BFS)
    up to a configurable page limit.

    Uses aiohttp with a concurrency semaphore for polite, efficient
    parallel fetching. Links are extracted from the same response body
    that provides content — no double-fetch.
    """

    def __init__(
        self,
        max_pages: Optional[int] = None,
        delay: Optional[float] = None,
        concurrency: int = 5,
    ):
        self.max_pages = max_pages or settings.MAX_CRAWL_PAGES
        self.delay = delay if delay is not None else settings.CRAWL_DELAY
        self.concurrency = concurrency
        self._semaphore: asyncio.Semaphore | None = None

    async def crawl(self, start_url: str) -> list[CrawledPage]:
        """
        Crawl a website starting from ``start_url`` using async BFS.

        Returns a list of CrawledPage objects with extracted content.
        """
        parsed_start = urlparse(start_url)
        base_domain = parsed_start.netloc

        visited: set[str] = set()
        queue: list[str] = [self._normalize_url(start_url)]
        pages: list[CrawledPage] = []

        self._semaphore = asyncio.Semaphore(self.concurrency)

        logger.info(
            f"Starting async crawl of {start_url} "
            f"(max {self.max_pages} pages, concurrency={self.concurrency})"
        )

        timeout = aiohttp.ClientTimeout(total=20)
        connector = aiohttp.TCPConnector(limit=self.concurrency, ssl=False)

        async with aiohttp.ClientSession(
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
            connector=connector,
        ) as session:
            while queue and len(pages) < self.max_pages:
                # Grab a batch of URLs to fetch concurrently
                batch_size = min(
                    self.concurrency,
                    self.max_pages - len(pages),
                    len(queue),
                )
                batch_urls: list[str] = []
                while queue and len(batch_urls) < batch_size:
                    url = queue.pop(0)
                    if url in visited:
                        continue
                    visited.add(url)
                    batch_urls.append(url)

                if not batch_urls:
                    break

                # Fetch batch concurrently
                tasks = [
                    self._fetch_and_extract(session, url, base_domain)
                    for url in batch_urls
                ]
                results = await asyncio.gather(*tasks, return_exceptions=True)

                for url, result in zip(batch_urls, results):
                    if isinstance(result, Exception):
                        logger.warning(f"Failed to crawl {url}: {result}")
                        continue
                    if result is None:
                        continue

                    page, discovered_links = result

                    if page and len(pages) < self.max_pages:
                        pages.append(page)
                        logger.info(
                            f"Crawled [{len(pages)}/{self.max_pages}]: {url} "
                            f"({len(page.content)} chars)"
                        )

                    # Enqueue new internal links
                    for link in discovered_links:
                        if link not in visited and link not in queue:
                            queue.append(link)

                # Polite delay between batches
                if self.delay > 0 and queue:
                    await asyncio.sleep(self.delay)

        logger.info(f"Crawl complete. {len(pages)} pages crawled from {start_url}")
        return pages

    async def _fetch_and_extract(
        self,
        session: aiohttp.ClientSession,
        url: str,
        base_domain: str,
    ) -> Optional[tuple[Optional[CrawledPage], list[str]]]:
        """
        Fetch a single page and extract both content and internal links
        from the same response (no double-fetch).
        """
        async with self._semaphore:
            try:
                async with session.get(url, allow_redirects=True) as response:
                    if response.status != 200:
                        logger.debug(f"Non-200 status ({response.status}) for {url}")
                        return None

                    content_type = response.headers.get("content-type", "")
                    if "text/html" not in content_type:
                        logger.debug(f"Skipping non-HTML content: {url}")
                        return None

                    html = await response.text(errors="replace")

            except asyncio.TimeoutError:
                logger.warning(f"Timeout fetching {url}")
                return None
            except aiohttp.ClientError as e:
                logger.warning(f"Client error for {url}: {e}")
                return None
            except Exception as e:
                logger.warning(f"Unexpected error fetching {url}: {e}")
                return None

        # Parse HTML once — extract content + links from same soup
        soup = BeautifulSoup(html, "lxml")

        # Extract links BEFORE removing nav/footer elements
        discovered_links = self._extract_links_from_soup(soup, url, base_domain)

        # Now remove unwanted elements for content extraction
        for tag in soup.find_all(EXCLUDED_TAGS):
            tag.decompose()

        title = ""
        if soup.title and soup.title.string:
            title = soup.title.string.strip()

        content = self._extract_text(soup)
        page = None
        if content and len(content.strip()) >= 50:
            page = CrawledPage(url=url, title=title, content=content)

        return page, discovered_links

    def _extract_text(self, soup: BeautifulSoup) -> str:
        """Extract clean text from a BeautifulSoup object."""
        main_content = (
            soup.find("main")
            or soup.find("article")
            or soup.find("div", {"role": "main"})
            or soup.find("div", {"id": "content"})
            or soup.find("div", {"class": "content"})
            or soup.body
        )

        if main_content is None:
            main_content = soup

        text = main_content.get_text(separator="\n", strip=True)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return "\n".join(lines)

    def _extract_links_from_soup(
        self, soup: BeautifulSoup, current_url: str, base_domain: str
    ) -> list[str]:
        """Extract internal links from an already-parsed soup object."""
        links: list[str] = []

        for anchor in soup.find_all("a", href=True):
            href = anchor["href"]
            full_url = urljoin(current_url, href)
            parsed = urlparse(full_url)

            # Only follow internal links (same domain)
            if parsed.netloc != base_domain:
                continue

            # Skip non-HTTP schemes
            if parsed.scheme not in ("http", "https"):
                continue

            # Skip file downloads / static assets
            if any(parsed.path.lower().endswith(ext) for ext in SKIP_EXTENSIONS):
                continue

            # Build clean URL without fragment
            clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
            if parsed.query:
                clean_url += f"?{parsed.query}"

            links.append(self._normalize_url(clean_url))

        return links

    @staticmethod
    def _normalize_url(url: str) -> str:
        """Normalize a URL by removing trailing slash and fragment."""
        parsed = urlparse(url)
        path = parsed.path.rstrip("/") or "/"
        normalized = f"{parsed.scheme}://{parsed.netloc}{path}"
        if parsed.query:
            normalized += f"?{parsed.query}"
        return normalized


# ---------------------------------------------------------------------------
# Convenience alias – keeps backward-compat import for routes that used
# ``WebCrawler``.  The old synchronous class is fully replaced.
# ---------------------------------------------------------------------------
WebCrawler = AsyncWebCrawler
