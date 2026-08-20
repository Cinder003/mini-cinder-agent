from __future__ import annotations

"""
Cinder FastAPI — autonomous coding agent server.  v2.0

Start with:
    uvicorn main:app --reload --port 8000

Or:
    python main.py

Environment variables (see .env.example):
    CINDER_MODEL_PROVIDER        (default: litellm)
    CINDER_MODEL                 (default: gemini-2.5-pro)
    CINDER_DEFAULT_CWD           (default: current working directory)
    CINDER_APPROVAL_POLICY       (default: auto_approve)
    CINDER_STATE_DIR             (default: ~/.cinder/state)
    CINDER_BRIDGE_ENABLED        (default: false)
"""

import importlib
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import models_router, stream_router, threads_router, turns_router
from app.config import get_settings
from app.errors import CinderError, ThreadNotFoundError, TurnNotFoundError


# ---------------------------------------------------------------------------
# Lifespan: DB init / teardown
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.state.db import init_db, close_db
    from app.state.turn_store import turn_store
    from app.core.services import services
    from app.config import get_settings

    settings = get_settings()
    await init_db()
    await turn_store.mark_incomplete_interrupted()
    
    # Start background services (SkillsWatcher, FileWatcher, etc.)
    await services.start(cwd=settings.cinder_default_cwd)
    
    yield
    
    await services.stop()
    await close_db()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _try_router(module: str, attr: str = "router"):
    try:
        mod = importlib.import_module(module)
        return getattr(mod, attr, None)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Cinder Autonomous Coding Agent",
        description=(
            "Pure-Python FastAPI port of the Cinder autonomous coding agent. "
            "Provides thread/turn management, real-time SSE streaming, "
            "shell execution with output cap, file patching, plan tracking, "
            "context compaction, agent memories, multi-agent spawning — "
            "powered through pluggable model providers with SQLite durable state."
        ),
        version="2.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------ #
    # CORS
    # ------------------------------------------------------------------ #
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------ #
    # Error handlers
    # ------------------------------------------------------------------ #

    @app.exception_handler(ThreadNotFoundError)
    async def _thread_not_found(request: Request, exc: ThreadNotFoundError):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(TurnNotFoundError)
    async def _turn_not_found(request: Request, exc: TurnNotFoundError):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(CinderError)
    async def _cinder_error(request: Request, exc: CinderError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    # ------------------------------------------------------------------ #
    # Core routers (always present)
    # ------------------------------------------------------------------ #
    app.include_router(threads_router)
    app.include_router(turns_router)
    app.include_router(stream_router)
    app.include_router(models_router)

    # ------------------------------------------------------------------ #
    # Optional routers — included if the module exists
    # ------------------------------------------------------------------ #
    for module in [
        "app.api.config",
        "app.api.fs",
        "app.api.search",
        "app.api.skills",
        "app.api.mcp",
        "app.api.feedback",
        "app.api.cinder_bridge",
    ]:
        r = _try_router(module)
        if r is not None:
            app.include_router(r)

    # ------------------------------------------------------------------ #
    # Minimal static demo UI (same-origin SSE)
    # ------------------------------------------------------------------ #
    _static_dir = Path(__file__).resolve().parent / "static"
    if _static_dir.is_dir():
        app.mount("/ui", StaticFiles(directory=str(_static_dir)), name="ui")

    # ------------------------------------------------------------------ #
    # Meta endpoints
    # ------------------------------------------------------------------ #

    @app.get("/", tags=["meta"])
    async def root():
        return {
            "service": "cinder-fastapi",
            "version": "2.0.0",
            "model": settings.cinder_model,
            "approval_policy": settings.cinder_approval_policy,
            "state": "sqlite",
            "docs": "/docs",
        }

    @app.get("/health", tags=["meta"])
    async def health():
        try:
            from app.state.db import get_db
            db = get_db()
            async with db.conn.execute("SELECT 1") as cur:
                await cur.fetchone()
            db_status = "ok"
        except Exception as exc:
            db_status = f"error: {exc}"
        return {"status": "ok", "db": db_status}

    return app


app = create_app()


# ---------------------------------------------------------------------------
# Direct entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
