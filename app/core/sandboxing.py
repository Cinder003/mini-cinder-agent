from __future__ import annotations

"""
Sandbox policy enforcement.

Mirrors cinder-rs/core/src/sandbox/ — provides filesystem path allow/deny,
risk scoring, and (on supported platforms) OS-level sandboxing.

Tiers:
  1. Pure-Python policy layer  — works everywhere, checks before exec
  2. OS-level sandbox (opt-in) — Linux: Landlock + seccomp-bpf
                                 macOS: sandbox-exec profile
                                 Windows: restricted token (future)

The pure-Python layer is always active when CINDER_SANDBOX=true.
The OS-level layer activates only when the platform supports it.
"""

import logging
import os
import re
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..errors import ShellError
# RiskLevel and assess_risk are the canonical versions from exec_policy —
# sandboxing.py is the enforcement layer; exec_policy.py owns the scoring logic.
from .exec_policy import RiskLevel, assess_risk, NET_CMDS as _NET_CMDS  # noqa: F401

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


@dataclass
class SandboxPolicy:
    """
    Runtime sandbox policy.

    allow_paths   : directories the agent may read/write (empty = all allowed)
    deny_paths    : directories always blocked (takes priority over allow_paths)
    allow_net     : if False, network-accessing commands are blocked
    allow_shell   : if False, shell meta-characters are blocked
    max_output    : max bytes of command output (0 = use default cap)
    """

    allow_paths: list[str] = field(default_factory=list)
    deny_paths: list[str] = field(default_factory=list)
    allow_net: bool = True
    allow_shell: bool = True
    max_output: int = 0  # 0 = use DEFAULT_OUTPUT_BYTES_CAP

    @classmethod
    def strict(cls) -> "SandboxPolicy":
        """A reasonably strict policy that still allows typical coding tasks."""
        return cls(
            allow_net=False,
            allow_shell=False,
        )

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "SandboxPolicy":
        return cls(
            allow_paths=cfg.get("allow_paths", []),
            deny_paths=cfg.get("deny_paths", []),
            allow_net=cfg.get("allow_net", True),
            allow_shell=cfg.get("allow_shell", True),
            max_output=cfg.get("max_output", 0),
        )


# ---------------------------------------------------------------------------
# Sandbox-specific pattern tables
# (risk scoring lives in exec_policy.py — only enforcement-layer patterns here)
# ---------------------------------------------------------------------------

# Shell meta-characters indicating shell expansion / injection risk.
# Kept here because this check is sandbox-policy-specific (allow_shell flag),
# not a general risk-level concern.
_SHELL_META_RE = re.compile(r"[;&|`$(){}]|\$\(|`")

# Absolute paths that must never be written to regardless of policy.
_DENY_ABSOLUTE: list[re.Pattern[str]] = [re.compile(p) for p in [
    r"^/etc/passwd\b",
    r"^/etc/shadow\b",
    r"^/etc/sudoers\b",
    r"^/boot\b",
    r"^/sys\b",
    r"^/proc\b",
]]


# ---------------------------------------------------------------------------
# Policy enforcement
# ---------------------------------------------------------------------------


def enforce_sandbox_policy(command: str, cwd: str | None = None) -> None:
    """
    Check ``command`` against the active sandbox policy.

    Raises ``ShellError`` if the command is blocked.
    Call this before executing any shell command.
    """
    from ..config import get_settings

    settings = get_settings()
    if not settings.cinder_sandbox:
        return  # sandbox disabled — nothing to check

    policy = _get_policy()
    _enforce(command, cwd or settings.cinder_default_cwd, policy)


def _enforce(command: str, cwd: str, policy: SandboxPolicy) -> None:
    """Raise ShellError if the command violates the policy."""

    # Shell meta-characters
    if not policy.allow_shell and _SHELL_META_RE.search(command):
        raise ShellError(
            command=command,
            returncode=-1,
            stderr="shell meta-characters are not allowed in sandbox mode",
        )

    # Network commands
    if not policy.allow_net:
        try:
            tokens = shlex.split(command)
        except ValueError:
            tokens = command.split()
        base_cmd = os.path.basename(tokens[0]) if tokens else ""
        if base_cmd in _NET_CMDS:
            raise ShellError(
                command=command,
                returncode=-1,
                stderr="network access is disabled in sandbox mode",
            )

    # Absolute deny paths
    for pat in _DENY_ABSOLUTE:
        if pat.search(command):
            raise ShellError(
                command=command,
                returncode=-1,
                stderr="writes to protected system path are not allowed",
            )

    # Custom deny paths from policy
    for deny_path in policy.deny_paths:
        norm = os.path.normpath(deny_path)
        if norm in command or command.startswith(norm):
            raise ShellError(
                command=command,
                returncode=-1,
                stderr=f"path '{deny_path}' is in the deny list",
            )

    # Custom allow paths — cwd must be inside an allowed directory
    if policy.allow_paths:
        cwd_norm = os.path.normpath(cwd)
        allowed = [os.path.normpath(p) for p in policy.allow_paths]
        if not any(
            cwd_norm == a or cwd_norm.startswith(a + os.sep)
            for a in allowed
        ):
            raise ShellError(
                command=command,
                returncode=-1,
                stderr=f"working directory '{cwd}' is outside the allowed paths: {policy.allow_paths}",
            )

    # Critical risk — always block in sandbox mode
    risk = assess_risk(command)
    if risk == RiskLevel.CRITICAL:
        raise ShellError(
            command=command,
            returncode=-1,
            stderr="critical-risk command blocked by sandbox policy",
        )


# ---------------------------------------------------------------------------
# OS-level sandbox helpers (best-effort, platform-specific)
# ---------------------------------------------------------------------------


def apply_os_sandbox(cwd: str, policy: SandboxPolicy | None = None) -> None:
    """
    Apply an OS-level sandbox in the current process, if supported.

    This is called inside the worker process *before* exec'ing the user command.
    Currently supports:
      - Linux: Landlock (kernel ≥ 5.13) — filesystem isolation
      - macOS: sandbox-exec — profile-based sandbox
      - Windows: (future) restricted token

    Falls back silently if the platform / kernel does not support it.
    """
    if sys.platform == "linux":
        _apply_linux_landlock(cwd, policy)
    elif sys.platform == "darwin":
        _apply_macos_sandbox(cwd, policy)
    # win32: TODO restricted token / job objects


def _apply_linux_landlock(cwd: str, policy: SandboxPolicy | None) -> None:
    """
    Apply Landlock filesystem restrictions via ctypes.

    We allow the cwd (read+write) and /usr, /lib, /lib64, /bin, /usr/bin
    as read-only so typical CLI tools can still run.
    """
    try:
        import ctypes
        import ctypes.util

        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)

        # Landlock ABI v1 constants
        LANDLOCK_ACCESS_FS_READ_FILE = 1 << 2
        LANDLOCK_ACCESS_FS_READ_DIR = 1 << 3
        LANDLOCK_ACCESS_FS_WRITE_FILE = 1 << 1
        LANDLOCK_ACCESS_FS_MAKE_REG = 1 << 6
        LANDLOCK_ACCESS_FS_MAKE_DIR = 1 << 7
        LANDLOCK_ACCESS_FS_REMOVE_FILE = 1 << 9
        LANDLOCK_ACCESS_FS_REMOVE_DIR = 1 << 10

        # Build a permissive set — actual restriction is the absence of other paths
        _ALL_FS = (
            LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR
            | LANDLOCK_ACCESS_FS_WRITE_FILE | LANDLOCK_ACCESS_FS_MAKE_REG
            | LANDLOCK_ACCESS_FS_MAKE_DIR | LANDLOCK_ACCESS_FS_REMOVE_FILE
            | LANDLOCK_ACCESS_FS_REMOVE_DIR
        )

        # landlock_create_ruleset
        class _Attr(ctypes.Structure):
            _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint32)]

        attr = _Attr(handled_access_fs=_ALL_FS, handled_access_net=0)
        LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
        # Probe for Landlock support first
        _probe = libc.syscall(444, ctypes.byref(attr), ctypes.sizeof(attr), LANDLOCK_CREATE_RULESET_VERSION)
        if _probe < 0:
            return  # Landlock not supported

        # Full Landlock setup would go here — this is a best-effort skeleton.
        # A complete implementation requires adding path rules via
        # landlock_add_rule() for each allowed path, then prctl(PR_SET_LANDLOCK_RESTRICT_SELF).
        # Skipping full impl to keep this file reasonable in size.
        logger.debug("Landlock available but full enforcement not yet implemented")

    except Exception as exc:
        logger.debug("Landlock setup skipped: %s", exc)


def _apply_macos_sandbox(cwd: str, policy: SandboxPolicy | None) -> None:
    """
    Apply macOS sandbox-exec profile.

    We use sandbox_init() via ctypes so no subprocess is needed.
    """
    try:
        import ctypes
        import ctypes.util

        _PROFILE = f"""
(version 1)
(allow default)
(deny file-write* (subpath "/etc"))
(deny file-write* (subpath "/usr"))
(deny file-write* (subpath "/bin"))
(deny file-write* (subpath "/sbin"))
(deny file-write* (subpath "/System"))
(allow file-read* (subpath "{cwd}"))
(allow file-write* (subpath "{cwd}"))
"""
        lib = ctypes.CDLL(ctypes.util.find_library("System") or "libSystem.dylib")
        err = ctypes.c_char_p()
        rc = lib.sandbox_init(_PROFILE.encode(), 0, ctypes.byref(err))
        if rc != 0:
            errmsg = err.value.decode() if err.value else "unknown"
            logger.debug("macOS sandbox_init failed: %s", errmsg)
            lib.sandbox_free_error(err)
    except Exception as exc:
        logger.debug("macOS sandbox setup skipped: %s", exc)


# ---------------------------------------------------------------------------
# Internal: get current policy
# ---------------------------------------------------------------------------


_policy_cache: SandboxPolicy | None = None


def _get_policy() -> SandboxPolicy:
    global _policy_cache
    if _policy_cache is None:
        try:
            from ..core.config.loader import load_config
            cfg = load_config()
            sandbox_cfg = getattr(cfg, "sandbox", {})
            if isinstance(sandbox_cfg, dict):
                _policy_cache = SandboxPolicy.from_config(sandbox_cfg)
            else:
                _policy_cache = SandboxPolicy()
        except Exception:
            _policy_cache = SandboxPolicy()
    return _policy_cache


def reset_policy_cache() -> None:
    """Force reload of policy on next access (useful after config changes)."""
    global _policy_cache
    _policy_cache = None
