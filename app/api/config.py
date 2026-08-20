from __future__ import annotations

from typing import Any
from fastapi import APIRouter
from pydantic import BaseModel

from ..config import get_settings
from ..core.config import (
    load_config,
    set_runtime_override,
    batch_set_runtime_overrides,
    get_runtime_overrides,
    clear_runtime_overrides,
)

router = APIRouter(prefix="/config", tags=["config"])


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class ConfigReadResponse(BaseModel):
    config: dict[str, Any]


class ConfigValueWriteRequest(BaseModel):
    key_path: str
    value: Any


class ConfigBatchWriteRequest(BaseModel):
    edits: list[ConfigValueWriteRequest]
    reload_user_config: bool = False


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/read", response_model=ConfigReadResponse)
def read_config() -> ConfigReadResponse:
    """Read resolved merged config + runtime overrides."""
    settings = get_settings()
    cfg = load_config(settings.cinder_default_cwd)
    return ConfigReadResponse(
        config={
            **cfg.__dict__,
            "runtime_overrides": get_runtime_overrides(),
        }
    )


@router.post("/writeValue")
def write_value(req: ConfigValueWriteRequest):
    """Write a single config value."""
    set_runtime_override(req.key_path, req.value)
    return {"status": "success", "key_path": req.key_path}


@router.post("/batchWrite")
def batch_write(req: ConfigBatchWriteRequest):
    """Batch write multiple config values."""
    edits = [(edit.key_path, edit.value) for edit in req.edits]
    batch_set_runtime_overrides(edits)
    return {"status": "success", "updated": len(edits)}


@router.post("/clearRuntimeOverrides")
def clear_runtime() -> dict[str, str]:
    clear_runtime_overrides()
    return {"status": "success"}


@router.post("/requirements")
def config_requirements_read():
    """Read network/sandbox requirements."""
    # Stub returning permissive defaults for Python
    return {
        "requirements": {
            "allowed_approval_policies": ["auto_approve", "require_approval"],
            "allowed_sandbox_modes": ["disabled", "standard"],
            "network": {
                "enabled": True,
                "allow_upstream_proxy": True,
                "dangerously_allow_non_loopback_proxy": True,
                "dangerously_allow_all_unix_sockets": True,
            }
        }
    }


@router.post("/experimentalFeatureEnablement")
def set_experimental_feature_enablement(req: dict):
    """Toggle experimental features."""
    return {"enablement": req.get("enablement", {})}
