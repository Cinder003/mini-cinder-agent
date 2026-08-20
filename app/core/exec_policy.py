from __future__ import annotations

"""
Execution policy: single source of truth for risk scoring and approval gating.

Mirrors cinder-rs/core/src/exec_policy.rs + safety.rs

Three concerns live here:
  1. RiskLevel enum          — shared by sandboxing.py (no duplication)
  2. assess_risk(command)    — canonical heuristic, used by both the policy
                               evaluator and the sandbox enforcer
  3. ExecPolicy / evaluate() — maps approval_policy + risk → allow/ask/reject

Pattern coverage merges both the original exec_policy.py and sandboxing.py
pattern tables so there is one place to add or tune patterns.
"""

import os
import re
import shlex
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence


# ---------------------------------------------------------------------------
# Risk levels  (canonical — imported by sandboxing.py, not redefined there)
# ---------------------------------------------------------------------------


class RiskLevel(str, Enum):
    SAFE = "safe"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# ---------------------------------------------------------------------------
# Policy modes
# ---------------------------------------------------------------------------


class ApprovalMode(str, Enum):
    AUTO = "auto_approve"
    ON_FAILURE = "on_failure"
    UNLESS_ALLOW = "unless_allow_listed"
    NEVER = "never"
    ON_DESTRUCTIVE = "on_destructive"


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------


@dataclass
class PolicyDecision:
    """Result of evaluating a command against the policy."""

    allowed: bool
    ask_user: bool
    rejected: bool
    risk_level: RiskLevel = RiskLevel.SAFE
    reason: str = ""


# ---------------------------------------------------------------------------
# Pattern tables  (merged from exec_policy.py + sandboxing.py)
# ---------------------------------------------------------------------------

# Commands whose base name alone signals CRITICAL risk (frozenset lookup = O(1))
CRITICAL_CMDS: frozenset[str] = frozenset({
    "mkfs", "mkfs.ext4", "mkfs.xfs", "mkfs.btrfs",
    "fdisk", "parted", "gdisk", "wipefs",
    "dd",
    "shred",
    "iptables", "ip6tables", "nftables",
    "halt", "poweroff", "reboot", "shutdown",
})

# Regex patterns that always indicate CRITICAL risk regardless of base command
_CRITICAL_PATTERNS: list[re.Pattern] = [re.compile(p) for p in [
    r"\brm\s+(-[rfRF]+\s+)?/",              # rm -rf /  (root wipe)
    r"\bchmod\s+-R\s+777\s+/",              # recursive world-write on /
    r"\bcurl\b.*\|\s*(?:ba)?sh",            # curl | sh/bash
    r"\bwget\b.*-O\s*-.*\|\s*(?:ba)?sh",   # wget -O - | bash
    r">\s*/etc/(?:passwd|shadow|sudoers)",  # overwrite critical system files
    r"\bsudo\s+rm\s+-rf\b",                # sudo rm -rf anything
    r":\(\)\s*\{.*\}",                      # classic fork bomb  :(){:|:&};:
    r":(){ :\|:& };:",                      # alternate fork bomb spelling
]]

# Regex patterns that indicate HIGH risk
_HIGH_PATTERNS: list[re.Pattern] = [re.compile(p) for p in [
    r"\brm\s+(-[rfRF]+|-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r)",  # rm -rf / rm -fr
    r"\bgit\s+push\s+.*--force\b",          # force push
    r"\bgit\s+reset\s+--hard\b",            # hard reset
    r"\bgit\s+clean\s+-[a-z]*f",            # git clean -f
    r"\btruncate\b",                         # truncate files
    r"\bsudo\b",                             # any sudo
    r"\bsu\s",                               # switch user
    r"\bchown\s",                            # change file owner
    r"\bchmod\s+[0-7]*[0-7][0-7][0-7]\s",  # chmod with numeric octal
    r"\bsystemctl\s+(?:stop|disable|mask)\b",  # stop services
    r"\bkill\s+-9\b",                        # SIGKILL
    r"\bkillall\b",
    r"\bpkill\b",
    r"\beval\b",                             # dynamic code eval
    r"\bexec\b",                             # process replacement
    r">\s*/dev/[sh]d[a-z]",                 # overwrite raw block device
    r"\bdrop\s+(?:table|database)\b",        # SQL destructive DDL
]]

# Regex patterns that indicate MEDIUM risk (require approval in on_destructive mode)
_MEDIUM_PATTERNS: list[re.Pattern] = [re.compile(p) for p in [
    r"\brm\s",                               # rm (without -rf)
    r"\bmv\s",                               # move (can overwrite)
    r"\bchmod\b",                            # permission change
    r"\bssh\b",
    r"\bscp\b",
    r"\brsync\b",
    r"\bcurl\b",                             # curl without piping (still network)
    r"\bwget\b",
    r"\bpip\s+install\b",
    r"\bnpm\s+install\b",
    r"\bapt(-get)?\s+install\b",
    r"\byum\s+install\b",
    r"\bbrew\s+install\b",
    r">\s*/etc/",                            # write to /etc
    r">\s*/usr/",                            # write to /usr
]]

# Commands that are inherently safe to run without approval
_SAFE_PATTERNS: list[re.Pattern] = [re.compile(p) for p in [
    r"^(?:cat|head|tail|less|more|bat)\s",
    r"^(?:ls|dir|find|locate|which|where)\s",
    r"^(?:grep|rg|ag|fd|awk|sed|cut|sort|uniq|wc)\s",
    r"^(?:echo|printf|pwd|whoami|id|date|uptime)\b",
    r"^(?:git\s+(?:log|status|diff|show|branch|remote|fetch|clone))\b",
    r"^(?:python|python3|node|npm\s+(?:list|test|run))\s",
    r"^(?:cargo\s+(?:test|check|clippy))\b",
    r"^(?:go\s+(?:test|vet|build|run))\b",
    r"^(?:make|cmake|ninja)\b",
    r"^(?:curl|wget)\s+(?!.*\|\s*(?:ba)?sh)",  # curl/wget not piped to shell
]]

# Network-capable base commands — default LOW if no higher pattern matches
NET_CMDS: frozenset[str] = frozenset({
    "curl", "wget", "ssh", "scp", "ftp", "sftp", "nc", "netcat",
    "nmap", "ping", "traceroute", "dig", "nslookup", "host",
    "rsync", "git", "svn",
})


# ---------------------------------------------------------------------------
# Canonical risk assessment
# ---------------------------------------------------------------------------


def assess_risk(command: str) -> RiskLevel:
    """
    Return the risk level for a shell command string.

    Order of checks (highest wins — first match returns):
      CRITICAL_CMDS (O(1) frozenset) → CRITICAL patterns → HIGH patterns
      → MEDIUM patterns → SAFE patterns → NET_CMDS fallback → LOW
    """
    cmd = command.strip()

    try:
        tokens = shlex.split(cmd)
    except ValueError:
        tokens = cmd.split()

    base_cmd = os.path.basename(tokens[0]) if tokens else ""

    # 1. Critical base commands
    if base_cmd in CRITICAL_CMDS:
        return RiskLevel.CRITICAL

    # 2. Critical patterns
    for p in _CRITICAL_PATTERNS:
        if p.search(cmd):
            return RiskLevel.CRITICAL

    # 3. High-risk patterns
    for p in _HIGH_PATTERNS:
        if p.search(cmd):
            return RiskLevel.HIGH

    # 4. Medium-risk patterns
    for p in _MEDIUM_PATTERNS:
        if p.search(cmd):
            return RiskLevel.MEDIUM

    # 5. Known-safe patterns
    for p in _SAFE_PATTERNS:
        if p.match(cmd):
            return RiskLevel.SAFE

    # 6. Network commands without higher-risk pattern → LOW
    if base_cmd in NET_CMDS:
        return RiskLevel.LOW

    return RiskLevel.LOW


# ---------------------------------------------------------------------------
# Policy evaluator
# ---------------------------------------------------------------------------


DEFAULT_ALLOW_LIST: list[str] = [
    "git ", "ls", "cat ", "head ", "tail ", "grep ", "rg ",
    "echo ", "printf ", "pwd", "which ", "find ", "sed ",
    "awk ", "wc ", "sort ", "uniq ", "diff ", "python ", "python3 ",
    "node ", "npm test", "npm run", "cargo test", "cargo check",
    "go test", "go vet", "make ", "cmake ",
]


@dataclass
class ExecPolicy:
    """
    Maps an approval_policy string + command risk level → PolicyDecision.

    Parameters
    ----------
    mode:
        One of the ApprovalMode values (auto_approve / on_failure /
        unless_allow_listed / never / on_destructive).
    allow_list:
        Prefixes unconditionally allowed in UNLESS_ALLOW mode.
    block_dangerous:
        When True, CRITICAL risk commands are always rejected regardless of mode.
    """

    mode: ApprovalMode = ApprovalMode.AUTO
    allow_list: list[str] = field(default_factory=lambda: list(DEFAULT_ALLOW_LIST))
    block_dangerous: bool = True

    def evaluate(self, command: str) -> PolicyDecision:
        risk = assess_risk(command)

        # CRITICAL commands are hard-blocked when block_dangerous is set
        if self.block_dangerous and risk == RiskLevel.CRITICAL:
            return PolicyDecision(
                allowed=False,
                ask_user=False,
                rejected=True,
                risk_level=risk,
                reason=f"Blocked by safety policy (risk=critical): {command[:80]}",
            )

        if self.mode == ApprovalMode.NEVER:
            return PolicyDecision(
                allowed=False,
                ask_user=False,
                rejected=True,
                risk_level=risk,
                reason="Approval policy is 'never' — all commands rejected.",
            )

        if self.mode == ApprovalMode.AUTO:
            return PolicyDecision(
                allowed=True, ask_user=False, rejected=False, risk_level=risk,
            )

        if self.mode == ApprovalMode.ON_DESTRUCTIVE:
            if risk in (RiskLevel.HIGH, RiskLevel.CRITICAL):
                return PolicyDecision(
                    allowed=False,
                    ask_user=True,
                    rejected=False,
                    risk_level=risk,
                    reason=f"Destructive command requires approval (risk={risk.value}).",
                )
            return PolicyDecision(allowed=True, ask_user=False, rejected=False, risk_level=risk)

        if self.mode == ApprovalMode.UNLESS_ALLOW:
            for prefix in self.allow_list:
                if command.strip().startswith(prefix):
                    return PolicyDecision(
                        allowed=True, ask_user=False, rejected=False, risk_level=risk,
                    )
            return PolicyDecision(
                allowed=False,
                ask_user=True,
                rejected=False,
                risk_level=risk,
                reason="Command not in allow list.",
            )

        if self.mode == ApprovalMode.ON_FAILURE:
            return PolicyDecision(allowed=True, ask_user=False, rejected=False, risk_level=risk)

        return PolicyDecision(
            allowed=False,
            ask_user=True,
            rejected=False,
            risk_level=risk,
            reason="Unknown approval mode; defaulting to ask.",
        )


def build_exec_policy(approval_policy: str, allow_list: list[str] | None = None) -> ExecPolicy:
    """Build an ExecPolicy from the string approval_policy value from the API."""
    try:
        mode = ApprovalMode(approval_policy)
    except ValueError:
        mode = ApprovalMode.AUTO
    return ExecPolicy(
        mode=mode,
        allow_list=allow_list or list(DEFAULT_ALLOW_LIST),
        block_dangerous=True,
    )
