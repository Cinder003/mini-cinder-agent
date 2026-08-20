from __future__ import annotations

import os
import importlib
from functools import lru_cache

_pydantic_settings = importlib.util.find_spec("pydantic_settings")
if _pydantic_settings is not None:  # pragma: no cover
    BaseSettings = importlib.import_module("pydantic_settings").BaseSettings
else:  # pragma: no cover - fallback for lightweight test envs
    from pydantic import BaseModel

    class BaseSettings(BaseModel):  # type: ignore[override]
        def __init__(self, **data):
            super().__init__(**data)


class Settings(BaseSettings):
    # Anthropic API
    anthropic_api_key: str = ""

    # Model configuration
    cinder_model_provider: str = "litellm"
    cinder_model: str = "gemini-2.5-pro"
    cinder_max_tokens: int = 65536

    # Direct provider credentials are retained for non-Docker local fallback
    # and tests. The dockerized deployment routes model traffic through LiteLLM.
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_mode: str = "chat_completions"  # chat_completions | responses

    # LiteLLM proxy (OpenAI-compatible gateway that routes to any backend)
    # This is the primary deployment path for the dockerized stack.
    litellm_base_url: str = "http://localhost:4000/v1"
    litellm_api_key: str = "sk-litellm"  # must match LITELLM_MASTER_KEY in infrastructure/litellm config
    litellm_api_mode: str = "chat_completions"  # chat_completions | responses
    litellm_timeout: float = 900.0
    litellm_max_retries: int = 3

    # Convenience aliases for local providers
    ollama_base_url: str = "http://localhost:11434/v1"
    lmstudio_base_url: str = "http://localhost:1234/v1"

    # Deterministic in-process provider for offline smoke tests
    cinder_fake_response_text: str = "[Fake provider: no turns configured]"
    cinder_fake_tool_json: str = ""

    # Agent behaviour
    cinder_default_cwd: str = os.getcwd()
    cinder_approval_policy: str = "auto_approve"  # auto_approve | require_approval
    cinder_max_loop_turns: int = 50  # safety cap on agent loop iterations
    cinder_default_mode_request_user_input: bool = True
    cinder_collab_tools_enabled: bool = True
    cinder_agent_jobs_tools_enabled: bool = True

    # Context and Limits
    cinder_context_window: int = 1_000_000
    cinder_compaction_trigger: float = 0.9  # percentage of context window before compaction fires
    cinder_turn_timeout_seconds: int = 3600  # hard wall-clock limit per turn (1 hour)

    # Hooks
    cinder_hooks: list[str] = []

    # Sandbox
    cinder_sandbox: bool = False

    # Memory subsystem (mirrors Rust memories:: config)
    cinder_enable_memory: bool = True          # Run phase-1 memory after each turn
    cinder_memory_max_rollouts: int = 5        # Max rollouts to process at startup
    cinder_memory_max_age_days: int = 30       # Ignore rollouts older than N days
    cinder_memory_min_idle_hours: int = 1      # Min hours idle before a rollout is eligible
    cinder_compact_user_message_max_chars: int = 80_000  # Max chars of historical user msgs kept

    # Rate limiting (adapted from OpenClaw session rate limiter)
    # Only applies to user-facing turns; subagent turns bypass the check.
    cinder_rate_limit_turns: int = 20        # max turns per window per thread
    cinder_rate_limit_window_seconds: int = 60  # window duration in seconds

    # Subagent depth/fan-out caps (adapted from OpenClaw spawn policy)
    cinder_max_subagent_depth: int = 3       # max recursive spawn depth
    cinder_max_subagent_children: int = 5    # max concurrent children per parent

    # Fidelity bridge to the real Cinder runtime.
    # The hand-written FastAPI implementation is a Python prototype. Enable
    # this bridge when you need the complete Cinder app-server behavior without
    # losing features from the Rust runtime.
    cinder_bridge_enabled: bool = False
    cinder_bridge_bin: str = "cinder"
    cinder_bridge_cwd: str | None = None
    cinder_bridge_config_overrides: str = ""
    cinder_bridge_request_timeout: float = 300.0
    cinder_bridge_server_request_timeout: float = 120.0
    cinder_bridge_auto_approve: bool = True
    cinder_bridge_approval_decision: str = "accept"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
