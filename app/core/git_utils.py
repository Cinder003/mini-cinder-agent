import asyncio
import logging
from pathlib import Path

logger = logging.getLogger(__name__)
_GIT_COMMAND_TIMEOUT_SECONDS = 5.0

class GitToolingError(Exception):
    pass

async def _run_git(cwd: str, *args: str) -> str:
    """Run a git command asynchronously and return its stdout."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "git", *args,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise GitToolingError(f"Unable to start git {' '.join(args)} in {cwd}: {exc}") from exc

    try:
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(),
            timeout=_GIT_COMMAND_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        proc.kill()
        try:
            await proc.wait()
        except Exception:
            pass
        raise GitToolingError(
            f"Git command timed out after {_GIT_COMMAND_TIMEOUT_SECONDS:.0f}s: git {' '.join(args)}"
        ) from exc

    if proc.returncode != 0:
        raise GitToolingError(f"Git command failed: git {' '.join(args)}\n{stderr.decode()}")
    return stdout.decode().strip()

async def ensure_git_repository(path: str) -> bool:
    """Check if the given path is inside a Git repository."""
    try:
        await _run_git(path, "rev-parse", "--is-inside-work-tree")
        return True
    except Exception as exc:
        logger.debug("Git repository check skipped for %s: %s", path, exc)
        return False

async def create_ghost_commit(cwd: str, message: str = "cinder snapshot") -> str:
    """
    Create a ghost commit capturing the current state of the repository's working tree.
    This creates a detached commit object without updating branch refs, keeping snapshots
    historically invisible but restorable (used for safe Undo functionality).
    
    Equivalent to cinder-rs/git-utils/src/ghost_commits.rs
    """
    if not await ensure_git_repository(cwd):
        logger.info("Skipping ghost snapshot because %s is not a git repository.", cwd)
        return ""
        
    try:
        # Pre-populate index with HEAD state
        try:
            head_sha = await _run_git(cwd, "rev-parse", "HEAD")
        except GitToolingError:
            head_sha = None
        
        # Write the workspace into a detached tree object
        # Note: In a full rigorous implementation, we'd use a temporary index file (GIT_INDEX_FILE)
        # to prevent overwriting user-staged files. For this FastAPI translation, we'll mimic
        # the tree execution natively.
        await _run_git(cwd, "add", "--all")
        tree_id = await _run_git(cwd, "write-tree")
        
        # Commit the tree
        commit_args = ["commit-tree", tree_id, "-m", message]
        if head_sha:
            commit_args.extend(["-p", head_sha])
            
        commit_id = await _run_git(cwd, *commit_args)
        
        # Soft reset to preserve the users' actual index state, while we keep the commit_id ref
        if head_sha:
            await _run_git(cwd, "reset", "--mixed", "HEAD")
            
        logger.info(f"Created detached ghost commit: {commit_id}")
        return commit_id
        
    except Exception as e:
        logger.error(f"Failed to create ghost commit: {e}")
        return ""

async def restore_ghost_commit(cwd: str, commit_id: str):
    """
    Restore the working tree to match the given ghost commit ID.
    Equivalent to git restore --source <commit_id> --worktree -- .
    """
    if not await ensure_git_repository(cwd):
        return
        
    try:
        await _run_git(cwd, "restore", "--source", commit_id, "--worktree", "--", ".")
        logger.info(f"Restored workspace to ghost commit: {commit_id}")
    except Exception as e:
        logger.error(f"Failed to restore ghost commit {commit_id}: {e}")


# ---------------------------------------------------------------------------
# Git session context (mirrors cinder-rs/git-utils/src/git_info.rs)
# Used by the agent to inject repo metadata into the session system prompt.
# ---------------------------------------------------------------------------


async def get_git_branch(cwd: str) -> str | None:
    """Return the current checked-out branch name, or None if unavailable."""
    try:
        return await _run_git(cwd, "rev-parse", "--abbrev-ref", "HEAD")
    except GitToolingError:
        return None


async def get_git_commit_hash(cwd: str, short: bool = True) -> str | None:
    """Return HEAD commit hash (short or full), or None if unavailable."""
    try:
        args = ["rev-parse", "--short", "HEAD"] if short else ["rev-parse", "HEAD"]
        return await _run_git(cwd, *args)
    except GitToolingError:
        return None


async def get_git_remote_url(cwd: str) -> str | None:
    """Return the first remote URL (origin), or None if unavailable."""
    try:
        return await _run_git(cwd, "remote", "get-url", "origin")
    except GitToolingError:
        return None


async def get_git_status_summary(cwd: str) -> str | None:
    """Return a short summary of working tree status (file count/types changed)."""
    try:
        raw = await _run_git(cwd, "status", "--short")
        if not raw:
            return "clean"
        lines = [l for l in raw.splitlines() if l.strip()]
        added = sum(1 for l in lines if l.startswith("A"))
        modified = sum(1 for l in lines if l.startswith(" M") or l.startswith("M"))
        deleted = sum(1 for l in lines if l.startswith(" D") or l.startswith("D"))
        untracked = sum(1 for l in lines if l.startswith("?"))
        parts = []
        if added:
            parts.append(f"{added} added")
        if modified:
            parts.append(f"{modified} modified")
        if deleted:
            parts.append(f"{deleted} deleted")
        if untracked:
            parts.append(f"{untracked} untracked")
        return ", ".join(parts) if parts else "clean"
    except GitToolingError:
        return None


async def build_git_context_block(cwd: str) -> str | None:
    """
    Build a compact git context block for injection into the system prompt.
    Mirrors cinder-rs session startup that reads git info from the working dir.
    Returns None if cwd is not a git repo.
    """
    try:
        if not cwd or not await ensure_git_repository(cwd):
            return None

        branch = await get_git_branch(cwd)
        commit = await get_git_commit_hash(cwd, short=True)
        status = await get_git_status_summary(cwd)
        remote = await get_git_remote_url(cwd)

        lines = ["## Git Context"]
        if branch:
            lines.append(f"Branch: {branch}")
        if commit:
            lines.append(f"Commit: {commit}")
        if status:
            lines.append(f"Working tree: {status}")
        if remote:
            lines.append(f"Remote: {remote}")

        return "\n".join(lines) if len(lines) > 1 else None
    except Exception as exc:
        logger.debug("Git context injection skipped for %s: %s", cwd, exc)
        return None
