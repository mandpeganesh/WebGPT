# WebGPT - AI-Powered Website Q&A System

A production-grade backend system that crawls websites, extracts and indexes their content using vector embeddings, and answers natural language questions about the content using **RAG (Retrieval-Augmented Generation)** with OpenAI GPT.

## Architecture

```
User Query
    |
    v
+-------------+     +----------------+     +-------------+
|   FastAPI    |---->| Async Crawler  |---->|  Chunker +  |
|  (REST API)  |     | (aiohttp+BFS)  |     |  Embedder   |
|  + slowapi   |     |  Background    |     |  (OpenAI)   |
+------+-------+     +----------------+     +------+------+
       |                                          |
       |  Query                                   | Store
       v                                          v
+-------------+     +--------------+     +-------------+
|  OpenAI GPT |<----|  Retriever   |<----|  ChromaDB   |
|  (Answer)   |     | (Similarity) |     |  (Vectors)  |
+------+------+     +--------------+     +-------------+
       |
       v
+-------------+     +--------------+
|   Redis     |     |   Session    |
|  (Cache)    |     |  (History)   |
+-------------+     +--------------+
```

### How It Works

1. **Crawl**: Async BFS crawler fetches pages concurrently via `aiohttp` with semaphore-controlled parallelism. Crawl runs as a background task — the API returns a `job_id` immediately.
2. **Extract**: BeautifulSoup extracts clean text from each HTML page. Links and content are extracted from the same response (no double-fetch).
3. **Chunk**: Content is split into overlapping text chunks using token-aware splitting (via `tiktoken`).
4. **Embed**: Each chunk is converted to a vector embedding using OpenAI's `text-embedding-ada-002`.
5. **Store**: Embeddings and metadata are stored in ChromaDB, organized by website.
6. **Query**: The question is embedded and the most similar chunks are retrieved via cosine similarity. Context is truncated to `MAX_CONTEXT_TOKENS` to prevent exceeding model limits.
7. **Answer**: Retrieved chunks + optional chat history are passed to OpenAI GPT for a grounded answer. Results are cached in Redis.

## Features

- **Async Crawling** — aiohttp-based concurrent crawler with configurable concurrency
- **Background Jobs** — Non-blocking crawl jobs with status polling (`/api/jobs/{id}`)
- **Redis Caching** — Query results cached to avoid repeated LLM calls (graceful fallback when Redis is unavailable)
- **Rate Limiting** — slowapi-based per-IP rate limits on all endpoints
- **Chat Sessions** — Session-based chat history with conversational context
- **Token-Aware Context** — MAX_CONTEXT_TOKENS enforcement prevents context overflow
- **Production Frontend** — Distinctive UI with Space Grotesk/Sora typography, gradient mesh backgrounds, CSS animations, chat interface
- **Graceful Degradation** — Works fully without Redis (in-memory fallback for sessions and no caching)

## Tech Stack

| Component         | Technology                           |
| ----------------- | ------------------------------------ |
| Backend Framework | FastAPI (Python 3.12+)               |
| Web Scraping      | aiohttp + BeautifulSoup (async)      |
| Vector Database   | ChromaDB                             |
| Embeddings        | OpenAI text-embedding-ada-002        |
| LLM               | OpenAI GPT-4.1-mini                  |
| Token Counting    | tiktoken                             |
| Caching           | Redis (async, optional)              |
| Rate Limiting     | slowapi                              |
| Validation        | Pydantic v2                          |
| Package Manager   | uv                                   |

## Project Structure

```
WebGPT/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app with lifespan, rate limiter, Redis
│   ├── config.py            # All configuration (OpenAI, Redis, rate limits, etc.)
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py        # REST API endpoints (crawl, query, sessions, status)
│   ├── services/
│   │   ├── __init__.py
│   │   ├── crawler.py       # Async web crawler (aiohttp + BFS)
│   │   ├── chunker.py       # Token-aware text splitting
│   │   ├── embedder.py      # OpenAI embedding generation
│   │   ├── vector_store.py  # ChromaDB storage & retrieval
│   │   ├── llm.py           # OpenAI chat completion (RAG + context truncation)
│   │   ├── job_manager.py   # Background crawl job tracking
│   │   ├── cache.py         # Redis caching service
│   │   └── chat_manager.py  # Session & chat history management
│   └── models/
│       ├── __init__.py
│       └── schemas.py       # Pydantic request/response models
├── static/
│   └── index.html           # Production frontend
├── pyproject.toml            # Project metadata & dependencies (uv)
├── uv.lock                   # Locked dependency versions
├── .python-version           # Python 3.12
├── .env.example              # Environment variable template
├── .gitignore
└── README.md
```

## Setup & Installation

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/getting-started/installation/) package manager
- An OpenAI API key ([get one here](https://platform.openai.com/api-keys))
- Redis (optional — app works without it)

### Steps

1. **Clone the repository**

   ```bash
   git clone https://github.com/<your-username>/WebGPT.git
   cd WebGPT
   ```

2. **Install dependencies**

   ```bash
   uv sync
   ```

3. **Configure environment variables**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and add your OpenAI API key:

   ```
   OPENAI_API_KEY=sk-your-key-here
   ```

4. **Run the server**

   ```bash
   uv run uvicorn app.main:app --reload
   ```

   The server starts at `http://localhost:8000`.

5. **Open the app**

   - Frontend: http://localhost:8000
   - API Docs (Swagger): http://localhost:8000/docs
   - API Docs (ReDoc): http://localhost:8000/redoc

### Optional: Start Redis

```bash
# Docker
docker run -d --name redis -p 6379:6379 redis:7

# Or install locally
redis-server
```

When Redis is available, query results are cached and chat sessions persist across restarts.

## API Documentation

### Base URL: `http://localhost:8000/api`

### Endpoints

#### 1. `POST /api/crawl` - Start a Crawl Job

Starts a background crawl job. Returns immediately with a `job_id`.

**Request Body:**

```json
{
  "url": "https://example.com",
  "max_pages": 10
}
```

**Response (200):**

```json
{
  "status": "pending",
  "message": "Crawl job started. Use /api/jobs/{job_id} to check progress.",
  "url": "https://example.com",
  "job_id": "a1b2c3d4e5f6"
}
```

#### 2. `GET /api/jobs/{job_id}` - Check Job Status

Poll the status of a crawl job.

**Response (200):**

```json
{
  "job_id": "a1b2c3d4e5f6",
  "status": "completed",
  "url": "https://example.com",
  "pages_crawled": 8,
  "chunks_created": 42,
  "started_at": "2026-03-01T12:00:00+00:00",
  "completed_at": "2026-03-01T12:01:30+00:00"
}
```

#### 3. `POST /api/query` - Ask a Question

Ask a question about a crawled website. Supports session-based chat.

**Request Body:**

```json
{
  "url": "https://example.com",
  "question": "What services does this company offer?",
  "session_id": null
}
```

**Response (200):**

```json
{
  "answer": "Based on the website content, the company offers...",
  "source_url": "https://example.com",
  "sources": ["https://example.com/services"],
  "session_id": "abc123def456",
  "cached": false
}
```

#### 4. `GET /api/status` - System Status

```json
{
  "status": "healthy",
  "websites_indexed": 3,
  "total_chunks": 156,
  "active_jobs": 1,
  "redis_connected": true
}
```

#### 5. `GET /api/websites` - List Indexed Websites

#### 6. `DELETE /api/websites?url=...` - Delete Website Data

#### 7. `GET /api/sessions/recent` - List Recent Chat Sessions

#### 8. `GET /api/sessions/{session_id}` - Get Session with Chat History

#### 9. `DELETE /api/sessions/{session_id}` - Delete a Chat Session

#### 10. `GET /api/jobs` - List All Crawl Jobs

## Configuration

All configuration is via environment variables (set in `.env`):

| Variable           | Default                | Description                          |
| ------------------ | ---------------------- | ------------------------------------ |
| OPENAI_API_KEY     | (required)             | Your OpenAI API key                  |
| EMBEDDING_MODEL    | text-embedding-ada-002 | OpenAI embedding model               |
| LLM_MODEL          | gpt-4.1-mini           | OpenAI chat model                    |
| CHROMA_PERSIST_DIR | ./chroma_data          | ChromaDB storage directory           |
| CHUNK_SIZE         | 1000                   | Target tokens per chunk              |
| CHUNK_OVERLAP      | 200                    | Overlap tokens between chunks        |
| MAX_CRAWL_PAGES    | 50                     | Default max pages to crawl           |
| CRAWL_DELAY        | 1.0                    | Seconds between crawl batches        |
| CRAWL_CONCURRENCY  | 5                      | Max concurrent page fetches          |
| TOP_K_RESULTS      | 5                      | Chunks retrieved per query           |
| MAX_CONTEXT_TOKENS | 3000                   | Max tokens in LLM context window     |
| REDIS_URL          | redis://localhost:6379/0 | Redis connection URL               |
| CACHE_TTL          | 3600                   | Cache expiry in seconds              |
| RATE_LIMIT_CRAWL   | 5/minute               | Rate limit for crawl endpoint        |
| RATE_LIMIT_QUERY   | 30/minute              | Rate limit for query endpoint        |
| RATE_LIMIT_DEFAULT | 60/minute              | Default rate limit for all endpoints |
| SESSION_TTL        | 86400                  | Session expiry in seconds (24h)      |
| MAX_CHAT_HISTORY   | 50                     | Max messages per session             |

## Design Decisions

### 1. RAG over Fine-Tuning

RAG was chosen because it works with any website without retraining, provides source attribution, is cost-effective, and stays current by re-crawling.

### 2. Async Crawling with aiohttp

Replaced synchronous `requests` with `aiohttp` for concurrent page fetching. A semaphore controls parallelism (default 5). Links and content are extracted from the same response body to avoid the double-fetch bug.

### 3. Background Jobs

Crawl jobs run as `asyncio.Task` background tasks. The API returns immediately with a `job_id` that clients poll for status. This prevents HTTP timeouts on large crawls.

### 4. Redis Caching with Graceful Fallback

Query results are cached in Redis to avoid repeated LLM calls. When Redis is unavailable, the app continues to work — just without caching. Sessions fall back to in-memory storage with LRU eviction.

### 5. Token-Aware Context Truncation

The LLM service enforces `MAX_CONTEXT_TOKENS` by truncating retrieved chunks that exceed the budget. This prevents exceeding model context windows.

### 6. Session-Based Chat History

Chat sessions maintain conversational context. The last 6 messages (3 turns) are included in LLM prompts for follow-up questions.

### 7. FastAPI Lifespan

Migrated from deprecated `@app.on_event("startup")` to the modern `lifespan` async context manager pattern.

## Example Usage

### Using cURL

```bash
# 1. Start a crawl (returns immediately)
curl -X POST http://localhost:8000/api/crawl \
  -H "Content-Type: application/json" \
  -d '{"url": "https://docs.python.org/3/tutorial/", "max_pages": 5}'

# 2. Check job status
curl http://localhost:8000/api/jobs/a1b2c3d4e5f6

# 3. Ask a question
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"url": "https://docs.python.org/3/tutorial/", "question": "How do I define a function?"}'

# 4. Check system status
curl http://localhost:8000/api/status
```

## License

MIT
