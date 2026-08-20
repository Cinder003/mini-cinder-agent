# LiteLLM (Docker gateway)

- **Config:** `config.yaml` in this folder is mounted into the `litellm-proxy` container as `/app/config.yaml`.
- **Environment:** Use the **repository root** `.env` (same file `docker compose` loads). LiteLLM receives `GEMINI_API_KEY`, `LITELLM_MASTER_KEY`, `LITELLM_DATABASE_URL`, Redis settings, etc., from `docker-compose.yml`.
- **Cinder app:** Set `CINDER_MODEL` to a `model_name` defined in `config.yaml` (default stack: `gemini-2.5-pro`). `LITELLM_API_KEY` in `.env` must match `LITELLM_MASTER_KEY` so the agent can call the proxy.

See `Doc/litellm_integration.md` for resilience patterns (retries, timeouts) in application code.
