"""
WebGPT - AI-Powered Website Q&A System
=======================================

Main application entry point. Sets up FastAPI with:
  - Lifespan context manager (replaces deprecated @app.on_event)
  - CORS middleware
  - Rate limiting via slowapi
  - Redis connection for caching and sessions
  - Static file serving
"""

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.api.routes import router as api_router
from app.config import settings
from app.services.cache import cache_service
from app.services.chat_manager import chat_manager

# ---------- Logging Configuration ----------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# ---------- Rate Limiter ----------

limiter = Limiter(key_func=get_remote_address, default_limits=[settings.RATE_LIMIT_DEFAULT])

# ---------- Lifespan ----------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown logic for the application."""
    # --- Startup ---
    if not settings.OPENAI_API_KEY:
        logger.warning(
            "OPENAI_API_KEY is not set! The application will not be able to "
            "generate embeddings or answers. Set it in your .env file."
        )
    else:
        logger.info("OpenAI API key configured.")

    logger.info(f"Embedding model: {settings.EMBEDDING_MODEL}")
    logger.info(f"LLM model: {settings.LLM_MODEL}")
    logger.info(f"ChromaDB path: {settings.CHROMA_PERSIST_DIR}")

    # Connect Redis (non-fatal if unavailable)
    redis_ok = await cache_service.connect()
    if redis_ok and cache_service._redis:
        chat_manager.set_redis(cache_service._redis)
        logger.info("Chat manager using Redis storage")
    else:
        logger.info("Chat manager using in-memory storage (Redis unavailable)")

    logger.info("WebGPT is ready!")

    yield  # Application runs here

    # --- Shutdown ---
    await cache_service.disconnect()
    logger.info("WebGPT shutting down.")


# ---------- Application Setup ----------

app = FastAPI(
    title="WebGPT",
    description=(
        "An AI-powered backend system that crawls websites and answers "
        "questions about their content using RAG (Retrieval-Augmented Generation)."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Attach limiter to app state (required by slowapi)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ---------- CORS Middleware ----------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- API Routes ----------

app.include_router(api_router, prefix="/api", tags=["WebGPT API"])

# ---------- Static Files (Frontend) ----------

static_dir = Path(__file__).parent.parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Serve the frontend."""
    index_path = static_dir / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {
        "message": "WebGPT API is running. Visit /docs for API documentation."
    }


# ---------- Run with Uvicorn ----------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
