from __future__ import annotations

"""
Bridge to the real Cinder app-server.

This module is intentionally a facade, not a reimplementation. The pure Python
agent in this FastAPI project covers only a subset of Cinder. For complete
runtime fidelity, the bridge starts `cinder app-server --listen stdio://` and
proxies arbitrary JSON-RPC methods to it.
"""

import json
import os
import queue
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from ..config import get_settings

JsonObject = dict[str, Any]
JsonValue = Any


class CinderBridgeError(RuntimeError):
    """Raised when the Cinder bridge cannot start or communicate."""


@dataclass
class PendingServerRequest:
    id: str
    method: str
    params: JsonObject
    created_at: float = field(default_factory=time.time)
    response: JsonObject | None = None
    event: threading.Event = field(default_factory=threading.Event)

    def to_dict(self) -> JsonObject:
        return {
            "id": self.id,
            "method": self.method,
            "params": self.params,
            "created_at": self.created_at,
        }


class CinderAppServerBridge:
    """Thread-safe stdio JSON-RPC client for `cinder app-server`."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None
        self._write_lock = threading.Lock()
        self._pending_responses: dict[str, queue.Queue[JsonObject]] = {}
        self._notifications: queue.Queue[JsonObject] = queue.Queue()
        self._server_request_notifications: queue.Queue[JsonObject] = queue.Queue()
        self._server_requests: dict[str, PendingServerRequest] = {}
        self._stderr_lines: list[str] = []
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._started = False
        self._initialized = False

    def start(self) -> None:
        if self._started and self._proc is not None and self._proc.poll() is None:
            return

        settings = get_settings()
        args = [settings.cinder_bridge_bin]
        for override in _split_overrides(settings.cinder_bridge_config_overrides):
            args.extend(["--config", override])
        args.extend(["app-server", "--listen", "stdio://"])

        env = os.environ.copy()
        self._proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=settings.cinder_bridge_cwd or None,
            env=env,
            bufsize=1,
        )
        self._started = True
        self._initialized = False
        self._stderr_lines.clear()

        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader_thread.start()

        self.initialize()

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        self._started = False
        self._initialized = False
        self._pending_responses.clear()
        self._server_requests.clear()

        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            proc.kill()

    def status(self) -> JsonObject:
        proc = self._proc
        return {
            "enabled": get_settings().cinder_bridge_enabled,
            "running": proc is not None and proc.poll() is None,
            "initialized": self._initialized,
            "pid": proc.pid if proc is not None else None,
            "pending_server_requests": len(self._server_requests),
            "stderr_tail": self.stderr_tail(),
        }

    def initialize(self) -> JsonObject:
        if self._initialized:
            return {"already_initialized": True}

        result = self.request(
            "initialize",
            {
                "clientInfo": {
                    "name": "cinder_fastapi_bridge",
                    "title": "Cinder FastAPI Bridge",
                    "version": "1.0.0",
                },
                "capabilities": {"experimentalApi": True},
            },
        )
        self.notify("initialized", {})
        self._initialized = True
        return _object_or_empty(result)

    def request(self, method: str, params: JsonObject | None = None) -> JsonValue:
        self._ensure_running()
        request_id = str(uuid.uuid4())
        response_queue: queue.Queue[JsonObject] = queue.Queue(maxsize=1)
        self._pending_responses[request_id] = response_queue

        try:
            self._write_message({"id": request_id, "method": method, "params": params or {}})
            timeout = get_settings().cinder_bridge_request_timeout
            message = response_queue.get(timeout=timeout)
        except queue.Empty as exc:
            raise CinderBridgeError(f"Timed out waiting for Cinder response to {method}") from exc
        finally:
            self._pending_responses.pop(request_id, None)

        if "error" in message:
            raise CinderBridgeError(json.dumps(message["error"], ensure_ascii=False))
        return message.get("result")

    def notify(self, method: str, params: JsonObject | None = None) -> None:
        self._ensure_running()
        self._write_message({"method": method, "params": params or {}})

    def next_notification(self, timeout: float = 1.0) -> JsonObject | None:
        try:
            return self._notifications.get(timeout=timeout)
        except queue.Empty:
            return None

    def next_server_request_notification(self, timeout: float = 1.0) -> JsonObject | None:
        try:
            return self._server_request_notifications.get(timeout=timeout)
        except queue.Empty:
            return None

    def list_server_requests(self) -> list[JsonObject]:
        return [request.to_dict() for request in self._server_requests.values()]

    def respond_to_server_request(self, request_id: str, response: JsonObject) -> bool:
        pending = self._server_requests.get(request_id)
        if pending is None:
            return False
        pending.response = response
        pending.event.set()
        return True

    def stderr_tail(self, limit: int = 40) -> str:
        return "\n".join(self._stderr_lines[-limit:])

    def _reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return

        for line in proc.stdout:
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                self._notifications.put(
                    {"method": "bridge/invalidLine", "params": {"line": line.rstrip("\n")}}
                )
                continue

            if not isinstance(message, dict):
                continue

            if "method" in message and "id" in message:
                response = self._handle_server_request(message)
                self._write_message({"id": message["id"], "result": response})
                continue

            if "method" in message and "id" not in message:
                self._notifications.put(message)
                continue

            response_id = str(message.get("id"))
            response_queue = self._pending_responses.get(response_id)
            if response_queue is not None:
                response_queue.put(message)
            else:
                self._notifications.put({"method": "bridge/orphanResponse", "params": message})

    def _handle_server_request(self, message: JsonObject) -> JsonObject:
        method = str(message.get("method", ""))
        params = message.get("params")
        params_obj = params if isinstance(params, dict) else {}

        settings = get_settings()
        if settings.cinder_bridge_auto_approve and _is_approval_method(method):
            return {"decision": settings.cinder_bridge_approval_decision}

        pending = PendingServerRequest(
            id=str(uuid.uuid4()),
            method=method,
            params=params_obj,
        )
        self._server_requests[pending.id] = pending
        self._server_request_notifications.put(pending.to_dict())

        try:
            if pending.event.wait(timeout=settings.cinder_bridge_server_request_timeout):
                return pending.response or {}
            return _default_server_request_response(method)
        finally:
            self._server_requests.pop(pending.id, None)

    def _drain_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        for line in proc.stderr:
            self._stderr_lines.append(line.rstrip("\n"))
            del self._stderr_lines[:-200]

    def _write_message(self, payload: JsonObject) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise CinderBridgeError(f"Cinder app-server is not running: {self.stderr_tail()}")
        with self._write_lock:
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()

    def _ensure_running(self) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            raise CinderBridgeError(f"Cinder app-server is not running: {self.stderr_tail()}")


def _split_overrides(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(";") if part.strip()]


def _object_or_empty(value: JsonValue) -> JsonObject:
    return value if isinstance(value, dict) else {}


def _is_approval_method(method: str) -> bool:
    return method in {
        "item/commandExecution/requestApproval",
        "item/fileChange/requestApproval",
        "tool/requestApproval",
    }


def _default_server_request_response(method: str) -> JsonObject:
    if _is_approval_method(method):
        return {"decision": get_settings().cinder_bridge_approval_decision}
    if method == "tool/requestUserInput":
        return {"answers": {}}
    return {}


bridge = CinderAppServerBridge()
