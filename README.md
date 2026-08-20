# Cinder FastAPI

Pure-Python FastAPI autonomous coding agent server with:

- thread/turn APIs
- real-time SSE streaming
- LiteLLM gateway integration (Gemini default)
- SQLite durable state
- optional bridge mode to the `cinder` runtime

## Features

- **Conversation model:** threads contain multiple turns
- **Async execution:** `POST /threads/{thread_id}/turns` starts a background agent task
- **Live events:** `GET /threads/{thread_id}/turns/{turn_id}/stream` via SSE
- **Tooling:** shell, file operations, approvals, steer/interruption
- **State:** SQLite + in-memory event queues
- **Docker stack:** app + LiteLLM + Redis + Postgres (+ optional Ollama profile)

## Project Layout

- `main.py` - FastAPI app bootstrap and router wiring
- `app/api/` - HTTP endpoints (`threads`, `turns`, `stream`, etc.)
- `app/core/` - agent loop, providers, tool runtime
- `app/state/` - SQLite-backed stores
- `app/storage/` - in-memory event/approval queues
- `infrastructure/litellm/config.yaml` - LiteLLM model routing
- `static/demo.html` - minimal browser client for thread/turn/SSE flow

## Requirements

- Python 3.10+ (local run)
- Docker Desktop + Docker Compose (recommended)

## Quick Start (Docker, recommended)

1. Copy env template:

```bash
cp .env.example .env
```

2. Edit `.env`:

- Set workspace mount:
  - `CINDER_WORKSPACE_DIR="D:\your\path\with spaces\repo"` (quote if spaces)
- Set key:
  - `GEMINI_API_KEY=...`
- Keep these aligned:
  - `LITELLM_MASTER_KEY=...`
  - `LITELLM_API_KEY=...` (must match master key value)

3. Start stack:

```bash
docker compose up -d --build
```

4. Open:

- API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Demo UI: [http://127.0.0.1:8000/ui/demo.html](http://127.0.0.1:8000/ui/demo.html)
- Health: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

## Quick Start (Local uvicorn)

```bash
python -m venv .venv
. .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

For local (no Docker), set `CINDER_DEFAULT_CWD` in `.env` to a real host path.

## Main API Flow

1. **Create thread**
   - `POST /threads`
2. **Start turn**
   - `POST /threads/{thread_id}/turns`
3. **Listen live events**
   - `GET /threads/{thread_id}/turns/{turn_id}/stream` (SSE)
4. **Optional poll fallback**
   - `GET /threads/{thread_id}/turns/{turn_id}`

Minimal turn payload:

```json
{
  "input": "Analyze the codebase"
}
```

## Continue Conversation

Use the **same thread** and start another turn on it:

- `POST /threads/{same_thread_id}/turns`

Create a new thread only when you want fresh context.

## LiteLLM Configuration

- Config file: `infrastructure/litellm/config.yaml`
- Default model alias maps to Gemini:
  - `default -> gemini/gemini-2.5-pro`
- Main app provider:
  - `CINDER_MODEL_PROVIDER=litellm`
  - `CINDER_MODEL=gemini-2.5-pro`

## Bridge Mode (optional)

`cinder` CLI is **not required** for normal operation.

Only needed when enabling bridge mode:

- `CINDER_BRIDGE_ENABLED=true`
- `CINDER_BRIDGE_BIN=cinder`

## Troubleshooting

- **LiteLLM unhealthy on compose up**
  - Ensure `LITELLM_MASTER_KEY` is set and matches `LITELLM_API_KEY`.
  - Check logs: `docker logs litellm-proxy --tail 100`
- **SSE reconnect spam after turn completion**
  - Demo client now auto-closes stream on terminal events (`turn/completed`, etc.).
  - Hard refresh browser if running older cached JS.
- **`409 Conflict` when starting turn**
  - A turn is already active in that thread. Wait, interrupt, or use a new thread.
- **Path mount issues on Windows**
  - Quote `CINDER_WORKSPACE_DIR` if path contains spaces.

## Notes

- The service name and env vars have been migrated from `codex` to `cinder`.
- If your directory name is still `codex_fastapi`, functionality is unaffected; only naming is pending.
