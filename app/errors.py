from __future__ import annotations


class CinderError(Exception):
    """Base exception for all Cinder agent errors."""


class ThreadNotFoundError(CinderError):
    def __init__(self, thread_id: str) -> None:
        super().__init__(f"Thread not found: {thread_id}")
        self.thread_id = thread_id


class TurnNotFoundError(CinderError):
    def __init__(self, turn_id: str) -> None:
        super().__init__(f"Turn not found: {turn_id}")
        self.turn_id = turn_id


class TurnAlreadyActiveError(CinderError):
    def __init__(self, thread_id: str) -> None:
        super().__init__(f"A turn is already active on thread: {thread_id}")
        self.thread_id = thread_id


class PatchError(CinderError):
    """Raised when apply_patch fails to parse or apply a patch."""


class ShellError(CinderError):
    """Raised when a shell command exits with non-zero status."""

    def __init__(self, command: str, returncode: int, stderr: str) -> None:
        super().__init__(f"Command failed (rc={returncode}): {command}\n{stderr}")
        self.command = command
        self.returncode = returncode
        self.stderr = stderr


class AgentLoopError(CinderError):
    """Raised when the autonomous agent loop hits an unrecoverable error."""


class ApprovalRequiredError(CinderError):
    """Raised when an action requires user approval but approval_policy forbids auto-approval."""

    def __init__(self, action_type: str, details: dict) -> None:
        super().__init__(f"Approval required for action: {action_type}")
        self.action_type = action_type
        self.details = details


class TurnRateLimitedError(CinderError):
    """Raised when a thread exceeds its per-window turn rate limit."""

    def __init__(self, thread_id: str, retry_after: int) -> None:
        super().__init__(
            f"Rate limit exceeded for thread {thread_id}. "
            f"Retry after {retry_after}s."
        )
        self.thread_id = thread_id
        self.retry_after = retry_after
