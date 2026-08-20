from __future__ import annotations

"""
Real MCP (Model Context Protocol) client implementation.

Mirrors cinder-rs/mcp-client and cinder-rs/mcp-types.

Supports:
  - stdio transport: spawn a subprocess and communicate via JSON-RPC over stdin/stdout
  - HTTP/SSE transport: connect to a running HTTP MCP server
  - Tool discovery: tools/list
  - Tool execution: tools/call
  - Resource listing: resources/list (optional)
  - Prompt listing: prompts/list (optional)
  - Server lifecycle: start, stop, restart-on-failure, health check
  - OAuth state tracking (for authenticated MCP servers)
"""

import asyncio
import json
import logging
import os
import sys
import uuid
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# JSON-RPC helpers
# ---------------------------------------------------------------------------

JSONRPC_VERSION = "2.0"
MCP_PROTOCOL_VERSION = "2024-11-05"


def _make_request(method: str, params: dict[str, Any] | None = None, req_id: str | None = None) -> str:
    obj: dict[str, Any] = {
        "jsonrpc": JSONRPC_VERSION,
        "id": req_id or str(uuid.uuid4()),
        "method": method,
    }
    if params is not None:
        obj["params"] = params
    return json.dumps(obj) + "\n"


def _make_notification(method: str, params: dict[str, Any] | None = None) -> str:
    obj: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "method": method}
    if params is not None:
        obj["params"] = params
    return json.dumps(obj) + "\n"


# ---------------------------------------------------------------------------
# Server config
# ---------------------------------------------------------------------------


@dataclass
class McpServerConfig:
    """Configuration for one MCP server."""

    name: str
    # Stdio transport
    command: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    # HTTP transport (mutually exclusive with command)
    url: str | None = None
    # Behaviour
    timeout: float = 30.0
    restart_on_failure: bool = True
    max_restarts: int = 3
    # OAuth
    oauth_token: str | None = None

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> "McpServerConfig":
        cmd = data.get("command", [])
        if isinstance(cmd, str):
            cmd = cmd.split()
        return cls(
            name=name,
            command=cmd,
            env=data.get("env", {}),
            cwd=data.get("cwd"),
            url=data.get("url"),
            timeout=float(data.get("timeout", 30.0)),
            restart_on_failure=bool(data.get("restart_on_failure", True)),
            max_restarts=int(data.get("max_restarts", 3)),
            oauth_token=data.get("oauth_token"),
        )


# ---------------------------------------------------------------------------
# Tool info
# ---------------------------------------------------------------------------


@dataclass
class McpTool:
    server_name: str
    name: str
    description: str
    input_schema: dict[str, Any]

    def to_anthropic_tool(self) -> dict[str, Any]:
        """Convert to Anthropic tool definition format."""
        return {
            "name": f"mcp__{self.server_name}__{self.name}",
            "description": f"[MCP:{self.server_name}] {self.description}",
            "input_schema": self.input_schema,
        }


# ---------------------------------------------------------------------------
# Stdio MCP connection
# ---------------------------------------------------------------------------


class _StdioMcpConn:
    """
    Manages a single stdio MCP server subprocess.

    JSON-RPC messages are sent via stdin; responses arrive on stdout.
    Stderr is captured for logging.
    """

    def __init__(self, config: McpServerConfig) -> None:
        self._cfg = config
        self._proc: asyncio.subprocess.Process | None = None
        self._pending: dict[str, asyncio.Future[Any]] = {}
        self._reader_task: asyncio.Task | None = None
        self._initialized = False
        self._tools: list[McpTool] = []
        self._restart_count = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Spawn the server subprocess and run MCP initialize handshake."""
        env = {**os.environ, **self._cfg.env}
        if self._cfg.oauth_token:
            env["MCP_AUTH_TOKEN"] = self._cfg.oauth_token

        cmd = self._cfg.command
        if not cmd:
            raise ValueError(f"MCP server '{self._cfg.name}' has no command configured")

        logger.info("Starting MCP server '%s': %s", self._cfg.name, " ".join(cmd))

        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=self._cfg.cwd,
            # Start in new process group so we can kill cleanly
            **({"start_new_session": True} if sys.platform != "win32" else {}),
        )

        # Start background readers
        self._reader_task = asyncio.create_task(self._read_loop())
        asyncio.create_task(self._stderr_drain())

        # MCP handshake
        await self._initialize()
        self._initialized = True

    async def stop(self) -> None:
        """Terminate the subprocess."""
        if self._proc and self._proc.returncode is None:
            try:
                if sys.platform != "win32":
                    import signal
                    try:
                        os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    self._proc.terminate()
                await asyncio.wait_for(self._proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                try:
                    self._proc.kill()
                except Exception:
                    pass

        if self._reader_task and not self._reader_task.done():
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass

        # Fail all pending requests
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(RuntimeError("MCP server stopped"))
        self._pending.clear()
        self._initialized = False

    # ------------------------------------------------------------------
    # MCP protocol
    # ------------------------------------------------------------------

    async def _initialize(self) -> None:
        """Send initialize request and await initialized notification."""
        resp = await self._call("initialize", {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {
                "roots": {"listChanged": False},
                "sampling": {},
            },
            "clientInfo": {
                "name": "cinder-fastapi",
                "version": "2.0.0",
            },
        })
        logger.debug(
            "MCP server '%s' initialized: protocol=%s, capabilities=%s",
            self._cfg.name,
            resp.get("protocolVersion", "unknown"),
            list((resp.get("capabilities") or {}).keys()),
        )
        # Send initialized notification (required by MCP spec)
        await self._notify("notifications/initialized")

    async def list_tools(self) -> list[McpTool]:
        """Discover all tools exposed by this server."""
        resp = await self._call("tools/list", {})
        tools_raw = resp.get("tools", [])
        tools: list[McpTool] = []
        for t in tools_raw:
            tools.append(McpTool(
                server_name=self._cfg.name,
                name=t["name"],
                description=t.get("description", ""),
                input_schema=t.get("inputSchema", {"type": "object", "properties": {}}),
            ))
        self._tools = tools
        return tools

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """Call a tool by name and return its result content."""
        resp = await self._call("tools/call", {
            "name": tool_name,
            "arguments": arguments,
        })
        # MCP returns { content: [...], isError: bool }
        if resp.get("isError"):
            content = resp.get("content", [])
            err_text = _extract_text(content) or "Tool returned an error"
            raise RuntimeError(f"MCP tool '{tool_name}' error: {err_text}")
        return resp.get("content", [])

    async def list_resources(self) -> list[dict[str, Any]]:
        resp = await self._call("resources/list", {})
        resources = resp.get("resources", [])
        if isinstance(resources, list):
            return [r for r in resources if isinstance(r, dict)]
        return []

    async def list_resource_templates(self) -> list[dict[str, Any]]:
        resp = await self._call("resources/templates/list", {})
        templates = resp.get("resourceTemplates", [])
        if isinstance(templates, list):
            return [t for t in templates if isinstance(t, dict)]
        return []

    async def read_resource(self, uri: str) -> Any:
        resp = await self._call("resources/read", {"uri": uri})
        return resp.get("contents", [])

    async def list_prompts(self) -> list[dict[str, Any]]:
        resp = await self._call("prompts/list", {})
        prompts = resp.get("prompts", [])
        if isinstance(prompts, list):
            return [p for p in prompts if isinstance(p, dict)]
        return []

    async def get_prompt(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"name": name}
        if arguments:
            params["arguments"] = arguments
        return await self._call("prompts/get", params)

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------

    async def _call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        req_id = str(uuid.uuid4())
        loop = asyncio.get_event_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending[req_id] = fut

        msg = _make_request(method, params, req_id=req_id)
        assert self._proc and self._proc.stdin
        self._proc.stdin.write(msg.encode())
        await self._proc.stdin.drain()

        try:
            result = await asyncio.wait_for(fut, timeout=self._cfg.timeout)
        except asyncio.TimeoutError:
            self._pending.pop(req_id, None)
            raise TimeoutError(f"MCP call '{method}' timed out after {self._cfg.timeout}s")

        return result

    async def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        msg = _make_notification(method, params)
        assert self._proc and self._proc.stdin
        self._proc.stdin.write(msg.encode())
        await self._proc.stdin.drain()

    async def _read_loop(self) -> None:
        """Read JSON-RPC messages from stdout and dispatch to pending futures."""
        assert self._proc and self._proc.stdout
        buf = b""
        try:
            while True:
                chunk = await self._proc.stdout.read(4096)
                if not chunk:
                    break
                buf += chunk
                # Process all complete newline-delimited messages
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        logger.debug("MCP server '%s' bad JSON: %s", self._cfg.name, exc)
                        continue
                    self._dispatch(obj)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("MCP read_loop for '%s' error: %s", self._cfg.name, exc)
        finally:
            # Fail any still-pending requests
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(RuntimeError("MCP server stdout closed"))
            self._pending.clear()

    def _dispatch(self, obj: dict[str, Any]) -> None:
        req_id = str(obj.get("id", ""))
        if "error" in obj:
            fut = self._pending.pop(req_id, None)
            if fut and not fut.done():
                err = obj["error"]
                fut.set_exception(RuntimeError(
                    f"MCP error {err.get('code')}: {err.get('message', 'unknown')}"
                ))
        elif "result" in obj and req_id in self._pending:
            fut = self._pending.pop(req_id, None)
            if fut and not fut.done():
                fut.set_result(obj["result"])
        else:
            # Notification or unknown — log and ignore
            method = obj.get("method", "")
            if method:
                logger.debug("MCP notification from '%s': %s", self._cfg.name, method)

    async def _stderr_drain(self) -> None:
        assert self._proc and self._proc.stderr
        try:
            while True:
                line = await self._proc.stderr.readline()
                if not line:
                    break
                logger.debug("MCP stderr [%s]: %s", self._cfg.name, line.decode(errors="replace").rstrip())
        except asyncio.CancelledError:
            pass
        except Exception:
            pass


# ---------------------------------------------------------------------------
# HTTP/SSE MCP connection (simple, non-streaming)
# ---------------------------------------------------------------------------


class _HttpMcpConn:
    """
    Minimal HTTP transport for MCP servers that expose a JSON-RPC endpoint.
    Requires the `httpx` package (optional dep).
    """

    def __init__(self, config: McpServerConfig) -> None:
        self._cfg = config
        self._tools: list[McpTool] = []

    async def start(self) -> None:
        # HTTP servers are assumed to be already running — just run initialize
        try:
            import httpx  # type: ignore[import]
            self._client = httpx.AsyncClient(
                base_url=self._cfg.url or "",
                timeout=self._cfg.timeout,
                headers={"Authorization": f"Bearer {self._cfg.oauth_token}"} if self._cfg.oauth_token else {},
            )
        except ImportError:
            raise RuntimeError("httpx is required for HTTP MCP transport: pip install httpx")
        await self._initialize()

    async def stop(self) -> None:
        if hasattr(self, "_client"):
            await self._client.aclose()

    async def _initialize(self) -> None:
        await self._call("initialize", {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "cinder-fastapi", "version": "2.0.0"},
        })

    async def list_tools(self) -> list[McpTool]:
        resp = await self._call("tools/list", {})
        tools: list[McpTool] = []
        for t in resp.get("tools", []):
            tools.append(McpTool(
                server_name=self._cfg.name,
                name=t["name"],
                description=t.get("description", ""),
                input_schema=t.get("inputSchema", {"type": "object", "properties": {}}),
            ))
        self._tools = tools
        return tools

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        resp = await self._call("tools/call", {"name": tool_name, "arguments": arguments})
        if resp.get("isError"):
            raise RuntimeError(f"MCP tool '{tool_name}' error: {_extract_text(resp.get('content', []))}")
        return resp.get("content", [])

    async def list_resources(self) -> list[dict[str, Any]]:
        resp = await self._call("resources/list", {})
        resources = resp.get("resources", [])
        if isinstance(resources, list):
            return [r for r in resources if isinstance(r, dict)]
        return []

    async def list_resource_templates(self) -> list[dict[str, Any]]:
        resp = await self._call("resources/templates/list", {})
        templates = resp.get("resourceTemplates", [])
        if isinstance(templates, list):
            return [t for t in templates if isinstance(t, dict)]
        return []

    async def read_resource(self, uri: str) -> Any:
        resp = await self._call("resources/read", {"uri": uri})
        return resp.get("contents", [])

    async def list_prompts(self) -> list[dict[str, Any]]:
        resp = await self._call("prompts/list", {})
        prompts = resp.get("prompts", [])
        if isinstance(prompts, list):
            return [p for p in prompts if isinstance(p, dict)]
        return []

    async def get_prompt(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"name": name}
        if arguments:
            params["arguments"] = arguments
        return await self._call("prompts/get", params)

    async def _call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "jsonrpc": JSONRPC_VERSION,
            "id": str(uuid.uuid4()),
            "method": method,
            "params": params,
        }
        resp = await self._client.post("/", json=payload)
        resp.raise_for_status()
        data = resp.json()
        if "error" in data:
            raise RuntimeError(f"MCP error: {data['error']}")
        return data.get("result", {})


# ---------------------------------------------------------------------------
# McpManager
# ---------------------------------------------------------------------------


class McpManager:
    """
    Lifecycle manager for all configured MCP servers.

    Responsibilities:
    - Start/stop server connections
    - Cache tool definitions per server
    - Route `execute_tool` calls to the correct server
    - Expose aggregated Anthropic tool definitions
    - Handle server restarts on failure
    """

    def __init__(self) -> None:
        self._configs: dict[str, McpServerConfig] = {}
        self._connections: dict[str, _StdioMcpConn | _HttpMcpConn] = {}
        self._tools_by_full_name: dict[str, tuple[str, str]] = {}  # full_name → (server, bare_name)
        self._all_tools: list[McpTool] = []
        self._started = False

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------

    def load_servers_from_config(self, mcp_config: dict[str, Any]) -> None:
        """Load server configs from the project config dict."""
        for name, data in mcp_config.items():
            self._configs[name] = McpServerConfig.from_dict(name, data)

    def add_server(self, config: McpServerConfig) -> None:
        self._configs[config.name] = config

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start_all(self) -> None:
        """Start all configured MCP servers and discover their tools."""
        tasks = [self._start_server(name) for name in list(self._configs.keys())]
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for name, result in zip(self._configs.keys(), results):
                if isinstance(result, BaseException):
                    logger.warning("Failed to start MCP server '%s': %s", name, result)
        self._started = True
        self._rebuild_tool_index()

    async def stop_all(self) -> None:
        """Stop all running MCP servers."""
        tasks = [conn.stop() for conn in self._connections.values()]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._connections.clear()
        self._all_tools.clear()
        self._tools_by_full_name.clear()
        self._started = False

    async def refresh_server(self, name: str) -> None:
        """Stop and restart one server, re-discovering its tools."""
        if name in self._connections:
            await self._connections[name].stop()
            del self._connections[name]
        await self._start_server(name)
        self._rebuild_tool_index()

    async def _start_server(self, name: str) -> None:
        cfg = self._configs.get(name)
        if not cfg:
            return
        try:
            if cfg.url:
                conn: _StdioMcpConn | _HttpMcpConn = _HttpMcpConn(cfg)
            else:
                conn = _StdioMcpConn(cfg)
            await conn.start()
            tools = await conn.list_tools()
            self._connections[name] = conn
            # Merge tools into master list (remove old from same server first)
            self._all_tools = [t for t in self._all_tools if t.server_name != name]
            self._all_tools.extend(tools)
            logger.info("MCP server '%s' started with %d tools", name, len(tools))
        except Exception as exc:
            logger.warning("MCP server '%s' failed to start: %s", name, exc)
            raise

    def _rebuild_tool_index(self) -> None:
        self._tools_by_full_name = {
            t.to_anthropic_tool()["name"]: (t.server_name, t.name)
            for t in self._all_tools
        }

    # ------------------------------------------------------------------
    # Tool access
    # ------------------------------------------------------------------

    def get_mcp_tool_definitions(self) -> list[dict[str, Any]]:
        """Return Anthropic-format tool definitions for all discovered MCP tools."""
        return [t.to_anthropic_tool() for t in self._all_tools]

    async def execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """
        Execute an MCP tool by its full qualified name (mcp__server__tool).

        Falls back to searching by bare tool name if the full name is not found.
        Returns a JSON-serialisable string result.
        """
        # Full name lookup (mcp__server__tool)
        if tool_name in self._tools_by_full_name:
            server_name, bare_name = self._tools_by_full_name[tool_name]
        else:
            # Bare name fallback — search all servers
            found = [(t.server_name, t.name) for t in self._all_tools if t.name == tool_name]
            if not found:
                return json.dumps({
                    "error": f"Unknown MCP tool: {tool_name}",
                    "available": list(self._tools_by_full_name.keys()),
                })
            server_name, bare_name = found[0]
            if len(found) > 1:
                logger.warning(
                    "Ambiguous MCP tool name '%s' found on multiple servers: %s — using first",
                    tool_name, [f[0] for f in found],
                )

        conn = self._connections.get(server_name)
        if not conn:
            return json.dumps({"error": f"MCP server '{server_name}' is not connected"})

        try:
            content = await conn.call_tool(bare_name, arguments)
            # content is a list of MCP content blocks
            result_text = _extract_text(content)
            if result_text is not None:
                return result_text
            # Return raw content as JSON if no text blocks
            return json.dumps(content)
        except Exception as exc:
            logger.warning("MCP tool '%s' on '%s' raised: %s", bare_name, server_name, exc)
            # Attempt restart if configured
            if self._configs.get(server_name, McpServerConfig(name=server_name)).restart_on_failure:
                asyncio.create_task(self._restart_server(server_name))
            return json.dumps({"error": str(exc)})

    async def list_resources(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for server_name, conn in self._connections.items():
            try:
                resources = await conn.list_resources()
                for resource in resources:
                    result.append(
                        {
                            "server": server_name,
                            "resource": resource,
                        }
                    )
            except Exception as exc:
                result.append(
                    {
                        "server": server_name,
                        "error": str(exc),
                    }
                )
        return result

    async def list_resource_templates(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for server_name, conn in self._connections.items():
            try:
                templates = await conn.list_resource_templates()
                for template in templates:
                    result.append(
                        {
                            "server": server_name,
                            "template": template,
                        }
                    )
            except Exception as exc:
                result.append(
                    {
                        "server": server_name,
                        "error": str(exc),
                    }
                )
        return result

    async def read_resource(self, server_name: str, uri: str) -> dict[str, Any]:
        conn = self._connections.get(server_name)
        if not conn:
            return {"error": f"MCP server '{server_name}' is not connected"}
        try:
            contents = await conn.read_resource(uri)
            return {"server": server_name, "uri": uri, "contents": contents}
        except Exception as exc:
            return {"server": server_name, "uri": uri, "error": str(exc)}

    async def list_prompts(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for server_name, conn in self._connections.items():
            try:
                prompts = await conn.list_prompts()
                for prompt in prompts:
                    result.append(
                        {
                            "server": server_name,
                            "prompt": prompt,
                        }
                    )
            except Exception as exc:
                result.append(
                    {
                        "server": server_name,
                        "error": str(exc),
                    }
                )
        return result

    async def get_prompt(
        self,
        server_name: str,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        conn = self._connections.get(server_name)
        if not conn:
            return {"error": f"MCP server '{server_name}' is not connected"}
        try:
            payload = await conn.get_prompt(name, arguments=arguments)
            return {"server": server_name, "name": name, "payload": payload}
        except Exception as exc:
            return {"server": server_name, "name": name, "error": str(exc)}

    async def _restart_server(self, name: str) -> None:
        cfg = self._configs.get(name)
        if not cfg:
            return
        restart_count = getattr(self, f"_restart_count_{name}", 0) + 1
        setattr(self, f"_restart_count_{name}", restart_count)
        if restart_count > cfg.max_restarts:
            logger.error("MCP server '%s' exceeded max restarts (%d), giving up", name, cfg.max_restarts)
            return
        logger.info("Restarting MCP server '%s' (attempt %d/%d)…", name, restart_count, cfg.max_restarts)
        await asyncio.sleep(min(2.0 ** restart_count, 30.0))  # exponential back-off
        try:
            await self.refresh_server(name)
        except Exception as exc:
            logger.warning("MCP server '%s' restart failed: %s", name, exc)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def server_status(self) -> list[dict[str, Any]]:
        """Return connection status for all configured servers."""
        statuses = []
        for name, cfg in self._configs.items():
            conn = self._connections.get(name)
            tools = [t.name for t in self._all_tools if t.server_name == name]
            statuses.append({
                "name": name,
                "transport": "http" if cfg.url else "stdio",
                "connected": conn is not None,
                "tool_count": len(tools),
                "tools": tools,
            })
        return statuses

    def check_skill_mcp_dependencies(
        self,
        skill_injections: list[Any],
    ) -> list[str]:
        """
        Check whether MCP server dependencies declared by injected skills are connected.
        Returns a list of warning messages for missing/unconnected dependencies.

        Mirrors cinder-rs mcp_skill_dependencies.rs: collect_missing_mcp_dependencies.
        """
        warnings: list[str] = []
        connected_servers = set(self._connections.keys())
        
        for skill in skill_injections:
            # New SkillsManager depth: use structured dependencies if available
            if hasattr(skill, "dependencies") and skill.dependencies:
                for tool_dep in skill.dependencies.tools:
                    if tool_dep.kind.lower() == "mcp" and tool_dep.value:
                        server_name = tool_dep.value
                        if server_name not in connected_servers:
                            warnings.append(
                                f"Skill '{skill.name}' requires MCP server '{server_name}' but it is not connected."
                            )
            else:
                # Fallback to heuristic for raw markdown injections (backwards compat)
                name = getattr(skill, "name", str(skill))
                contents = getattr(skill, "contents", "")
                import re
                mcp_mentions = re.findall(r"(?i)mcp[_\-\s]+server[:\s]+([^\s\n]+)", contents)
                for server_ref in mcp_mentions:
                    server_name = server_ref.strip("\"',.;")
                    if server_name and server_name not in connected_servers:
                        warnings.append(
                            f"Skill '{name}' declares MCP dependency '{server_name}' but it is not connected."
                        )
        return warnings


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_text(content: Any) -> str | None:
    """Extract plain text from MCP content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts) if parts else None
    return None


# ---------------------------------------------------------------------------
# Global singleton
# ---------------------------------------------------------------------------

mcp_manager = McpManager()
