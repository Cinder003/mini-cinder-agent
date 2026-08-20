from __future__ import annotations

"""
Config layer stack.

Mirrors cinder-rs/core/src/config_loader/ and cinder-rs/core/src/config/.

Precedence (highest → lowest):
  1. Per-request overrides (from API body)
  2. Project config  (.cinder/config.toml in cwd or any parent)
  3. User config     (~/.cinder/config.toml)
  4. System config   (/etc/cinder/config.toml  or  $CINDER_SYSTEM_CONFIG)
  5. Environment variables (CINDER_MODEL, CINDER_APPROVAL_POLICY, …)
  6. Built-in defaults

TOML is the canonical file format.  JSON is also accepted.
"""

import json
import logging
import os
import pathlib
from dataclasses import dataclass, field
from typing import Any

from .runtime_overrides import get_runtime_overrides

logger = logging.getLogger(__name__)

# Try to import tomllib (Python 3.11+) or tomli as fallback
try:
    import tomllib  # type: ignore
    _HAS_TOML = True
except ImportError:
    try:
        import tomli as tomllib  # type: ignore
        _HAS_TOML = True
    except ImportError:
        _HAS_TOML = False
        logger.debug("tomllib/tomli not available — TOML config files will be skipped")


# ---------------------------------------------------------------------------
# Config value struct
# ---------------------------------------------------------------------------


@dataclass
class LayeredConfig:
    """Resolved configuration with the highest-precedence value for each key."""

    model: str = "gemini-2.5-pro"
    model_provider: str = "litellm"
    cwd: str = field(default_factory=os.getcwd)
    approval_policy: str = "auto_approve"
    personality: str | None = None
    base_instructions: str | None = None
    developer_instructions: str | None = None
    max_tokens: int = 8192
    max_loop_turns: int = 50
    max_turn_tokens: int = 0  # 0 = no per-turn token budget; >0 = hard cap
    collab_tools_enabled: bool = True
    agent_jobs_tools_enabled: bool = True
    default_mode_request_user_input: bool = True
    mcp_resource_tools_enabled: bool = True
    mcp_prompt_tools_enabled: bool = True
    reasoning_effort: str | None = None
    sandbox: str | None = None
    ephemeral: bool = False

    # Hook script paths
    session_start_hooks: list[str] = field(default_factory=list)
    user_prompt_submit_hooks: list[str] = field(default_factory=list)
    pre_tool_use_hooks: list[str] = field(default_factory=list)
    post_tool_use_hooks: list[str] = field(default_factory=list)

    # MCP servers config
    mcp_servers: dict[str, Any] = field(default_factory=dict)

    # Raw merged config dict (for introspection)
    _raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def merge_request_overrides(self, overrides: dict[str, Any]) -> "LayeredConfig":
        """Return a new config with per-request overrides applied."""
        import copy
        result = copy.copy(self)
        for k, v in overrides.items():
            if v is None:
                continue
            if hasattr(result, k):
                setattr(result, k, v)
        return result


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------


def _find_project_config(cwd: str) -> pathlib.Path | None:
    """Walk up from cwd looking for .cinder/config.toml or .cinder/config.json."""
    current = pathlib.Path(cwd).resolve()
    while True:
        for fname in ("config.toml", "config.json"):
            candidate = current / ".cinder" / fname
            if candidate.is_file():
                return candidate
        parent = current.parent
        if current == parent:
            break
        current = parent
    return None


def _find_user_config() -> pathlib.Path | None:
    cinder_home = pathlib.Path(os.environ.get("CINDER_HOME", pathlib.Path.home() / ".cinder"))
    for fname in ("config.toml", "config.json"):
        p = cinder_home / fname
        if p.is_file():
            return p
    return None


def _find_system_config() -> pathlib.Path | None:
    sys_path = os.environ.get("CINDER_SYSTEM_CONFIG")
    if sys_path:
        p = pathlib.Path(sys_path)
        if p.is_file():
            return p
    for candidate in ("/etc/cinder/config.toml", "/etc/cinder/config.json"):
        p = pathlib.Path(candidate)
        if p.is_file():
            return p
    return None


# ---------------------------------------------------------------------------
# File parsing
# ---------------------------------------------------------------------------


def _parse_config_file(path: pathlib.Path) -> dict[str, Any]:
    """Parse a TOML or JSON config file."""
    try:
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".toml":
            if not _HAS_TOML:
                logger.warning("Cannot parse %s: tomllib not available", path)
                return {}
            return tomllib.loads(text)
        else:
            return json.loads(text)
    except Exception as exc:
        logger.warning("Failed to parse config file %s: %s", path, exc)
        return {}


# ---------------------------------------------------------------------------
# Env var layer
# ---------------------------------------------------------------------------


def _env_layer() -> dict[str, Any]:
    """Read CINDER_* environment variables into a config dict."""
    result: dict[str, Any] = {}

    def _get(key: str) -> str | None:
        return os.environ.get(key) or None

    if v := _get("CINDER_MODEL"):
        result["model"] = v
    if v := _get("CINDER_MODEL_PROVIDER"):
        result["model_provider"] = v
    if v := _get("CINDER_DEFAULT_CWD"):
        result["cwd"] = v
    if v := _get("CINDER_APPROVAL_POLICY"):
        result["approval_policy"] = v
    if v := _get("CINDER_MAX_TOKENS"):
        try:
            result["max_tokens"] = int(v)
        except ValueError:
            pass
    if v := _get("CINDER_MAX_LOOP_TURNS"):
        try:
            result["max_loop_turns"] = int(v)
        except ValueError:
            pass
    if v := _get("CINDER_PERSONALITY"):
        result["personality"] = v
    if v := _get("CINDER_SANDBOX"):
        result["sandbox"] = v
    if v := _get("CINDER_COLLAB_TOOLS_ENABLED"):
        result["collab_tools_enabled"] = v.lower() in ("1", "true", "yes", "on")
    if v := _get("CINDER_AGENT_JOBS_TOOLS_ENABLED"):
        result["agent_jobs_tools_enabled"] = v.lower() in ("1", "true", "yes", "on")
    if v := _get("CINDER_DEFAULT_MODE_REQUEST_USER_INPUT"):
        result["default_mode_request_user_input"] = v.lower() in ("1", "true", "yes", "on")
    if v := _get("CINDER_MCP_RESOURCE_TOOLS_ENABLED"):
        result["mcp_resource_tools_enabled"] = v.lower() in ("1", "true", "yes", "on")
    if v := _get("CINDER_MCP_PROMPT_TOOLS_ENABLED"):
        result["mcp_prompt_tools_enabled"] = v.lower() in ("1", "true", "yes", "on")
    return result


# ---------------------------------------------------------------------------
# Merger
# ---------------------------------------------------------------------------


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge override into base, overriding scalars and deep-merging dicts."""
    result = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        elif v is not None:
            result[k] = v
    return result


def _dict_to_config(d: dict[str, Any], defaults: LayeredConfig) -> LayeredConfig:
    """Apply a raw dict to a LayeredConfig, returning a new instance."""
    import copy
    result = copy.copy(defaults)
    result._raw = d

    _str_keys = {"model", "model_provider", "cwd", "approval_policy",
                 "personality", "base_instructions", "developer_instructions",
                 "reasoning_effort", "sandbox"}
    _int_keys = {"max_tokens", "max_loop_turns", "max_turn_tokens"}
    _bool_keys = {"ephemeral"}
    _bool_keys.update(
        {
            "collab_tools_enabled",
            "agent_jobs_tools_enabled",
            "default_mode_request_user_input",
            "mcp_resource_tools_enabled",
            "mcp_prompt_tools_enabled",
        }
    )
    _list_keys = {"session_start_hooks", "user_prompt_submit_hooks",
                  "pre_tool_use_hooks", "post_tool_use_hooks"}

    for k in _str_keys:
        if k in d and d[k] is not None:
            setattr(result, k, str(d[k]))
    for k in _int_keys:
        if k in d:
            try:
                setattr(result, k, int(d[k]))
            except (TypeError, ValueError):
                pass
    for k in _bool_keys:
        if k in d:
            setattr(result, k, bool(d[k]))
    for k in _list_keys:
        if k in d and isinstance(d[k], list):
            setattr(result, k, d[k])
    if "mcp_servers" in d and isinstance(d["mcp_servers"], dict):
        result.mcp_servers = d["mcp_servers"]

    # Support nested [model] table
    model_table = d.get("model", {})
    if isinstance(model_table, dict):
        if "id" in model_table:
            result.model = model_table["id"]
        if "provider" in model_table:
            result.model_provider = model_table["provider"]

    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class ConfigLoader:
    """Loads and merges config from all layers."""

    def load(self, cwd: str | None = None) -> LayeredConfig:
        """Load the full config stack for the given cwd."""
        use_cwd = cwd or os.getcwd()

        # Start with built-in defaults
        merged: dict[str, Any] = {}

        # Layer: system config (lowest precedence)
        sys_path = _find_system_config()
        if sys_path:
            merged = _deep_merge(merged, _parse_config_file(sys_path))
            logger.debug("Loaded system config: %s", sys_path)

        # Layer: user config
        user_path = _find_user_config()
        if user_path:
            merged = _deep_merge(merged, _parse_config_file(user_path))
            logger.debug("Loaded user config: %s", user_path)

        # Layer: project config
        proj_path = _find_project_config(use_cwd)
        if proj_path:
            merged = _deep_merge(merged, _parse_config_file(proj_path))
            logger.debug("Loaded project config: %s", proj_path)

        # Layer: environment variables (higher precedence than files)
        merged = _deep_merge(merged, _env_layer())
        # Layer: process runtime overrides (highest precedence in this server)
        merged = _deep_merge(merged, get_runtime_overrides())

        defaults = LayeredConfig(cwd=use_cwd)
        return _dict_to_config(merged, defaults)


# Module-level singleton
_loader = ConfigLoader()


def load_config(cwd: str | None = None) -> LayeredConfig:
    """Load the full config stack.  Cached per-process (not per-request)."""
    return _loader.load(cwd)
