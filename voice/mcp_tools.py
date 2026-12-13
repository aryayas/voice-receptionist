"""Use tools from ANOTHER program, over MCP (Model Context Protocol).

The Finale connects this voice agent to JobHunt Agent. They can't share one
Python environment (JobHunt needs LangGraph + Tavily, we need Whisper + Edge),
so JobHunt runs as a separate process and offers its tools over MCP:

    voice agent (this venv)                     JobHunt (its own venv)
    McpToolbox  --- starts --->  python tracker_mcp_server.py
                <-- stdin/stdout: "list tools", "call tool X with args" -->

McpToolbox has the same two methods as B4's Toolbox:
    declarations()  -> tool descriptions for Gemini (DISCOVERED at runtime)
    call(name, args) -> dict, never raises
so brain.py works with it unchanged.

The MCP client library is async; our agent is ordinary blocking code. So the
MCP session lives in its own thread with its own event loop, and call() hands
work to it with run_coroutine_threadsafe(): the same thread-bridge idea as B6.
"""

import asyncio
import json
import os
import sys
import threading
from typing import Callable

DEFAULT_TIMEOUT = 240  # JobHunt's full search takes about a minute; leave headroom


def clean_schema(schema):
    """Drop 'title' keys pydantic adds everywhere; Gemini doesn't need them."""
    if isinstance(schema, dict):
        return {k: clean_schema(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [clean_schema(v) for v in schema]
    return schema


def result_to_dict(result) -> dict:
    """Turn an MCP CallToolResult into the plain dict Gemini expects back."""
    text = "\n".join(getattr(c, "text", "") for c in (result.content or []) if getattr(c, "text", None))
    is_error = getattr(result, "is_error", None)
    if is_error is None:                        # older client versions use camelCase
        is_error = getattr(result, "isError", False)
    if is_error:
        return {"error": text or "The tool failed."}
    structured = getattr(result, "structured_content", None)
    if structured is None:
        structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        return structured
    if text:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {"result": text}
        return parsed if isinstance(parsed, dict) else {"result": parsed}
    return {"result": None}


class McpToolbox:
    def __init__(self, command: str, args: list[str], cwd: str | None = None,
                 env: dict | None = None, timeout: float = DEFAULT_TIMEOUT,
                 name: str = "mcp", log: Callable[[str], None] = lambda m: None,
                 errlog_path: str | None = None,
                 on_server_log: Callable[[str], None] | None = None):
        self.command, self.args, self.cwd = command, args, cwd
        self.extra_env = env or {}
        self.timeout = timeout
        self.name = name
        self.log = log
        self.tools: list = []            # MCP tool objects, discovered on start()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._session = None
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self._thread: threading.Thread | None = None
        self.error: BaseException | None = None
        # The server's stderr goes to a FILE, not our terminal. On Windows, a terminal's
        # stderr handle can be unusable in the child ("[Errno 9] Bad file descriptor").
        # A tail thread then shows new lines live via on_server_log.
        self.errlog_path = errlog_path
        self.on_server_log = on_server_log
        self._tail_stop = threading.Event()

    # ------------------------------------------------------------ lifecycle
    def start(self, wait: float = 60) -> "McpToolbox":
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"mcp-{self.name}")
        self._thread.start()
        if not self._ready.wait(wait):
            raise TimeoutError(f"MCP server '{self.name}' did not start within {wait:.0f}s.")
        if self.error is not None:
            raise RuntimeError(f"Could not start MCP server '{self.name}': {self.error}") from self.error
        return self

    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        try:
            self._loop.run_until_complete(self._session_main())
        except BaseException as e:  # startup failure: report it to start()
            self.error = e
        finally:
            self._ready.set()
            self._loop.close()

    async def _session_main(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import get_default_environment, stdio_client

        env = {**get_default_environment(),
               # The server prints emojis to stderr: force UTF-8 so Windows
               # doesn't crash with UnicodeEncodeError (its default is cp1252)
               "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", **self.extra_env}
        params = StdioServerParameters(command=self.command, args=self.args,
                                       cwd=self.cwd, env=env)
        self._stop = asyncio.Event()
        errlog = sys.stderr
        if self.errlog_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.errlog_path)), exist_ok=True)
            errlog = open(self.errlog_path, "a", encoding="utf-8")
            if self.on_server_log:
                threading.Thread(target=self._tail, args=(errlog.tell(),), daemon=True).start()
        try:
            await self._serve(stdio_client(params, errlog=errlog))
        finally:
            if errlog is not sys.stderr:
                errlog.close()

    async def _serve(self, client) -> None:
        from mcp import ClientSession

        async with client as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                self.tools = list((await session.list_tools()).tools)
                self._session = session
                self.log(f"connected to '{self.name}', tools: {', '.join(self.tool_names)}")
                self._ready.set()
                await self._stop.wait()       # keep the session open until close()

    def _tail(self, start: int) -> None:
        """Show the server's new log lines as they appear (like `tail -f`)."""
        with open(self.errlog_path, encoding="utf-8", errors="replace") as f:
            f.seek(start)
            while not self._tail_stop.is_set():
                line = f.readline()
                if not line:
                    self._tail_stop.wait(0.2)
                    continue
                line = line.rstrip()
                if line and "Processing request of type" not in line:  # MCP's own chatter
                    self.on_server_log(line)

    def close(self) -> None:
        self._tail_stop.set()
        if self._loop is not None and self._stop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread is not None:
            self._thread.join(timeout=10)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()
        return False

    # ------------------------------------------------------------ Toolbox interface
    @property
    def tool_names(self) -> list[str]:
        return [t.name for t in self.tools]

    def declarations(self) -> list:
        from google.genai import types
        decls = []
        for t in self.tools:
            schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {}
            decls.append(types.FunctionDeclaration(
                name=t.name, description=(t.description or "").strip(),
                parameters_json_schema=clean_schema(schema) or {"type": "object", "properties": {}}))
        return [types.Tool(function_declarations=decls)]

    def call(self, name: str, args: dict | None) -> dict:
        """Run a remote tool. NEVER raises: errors come back as {'error': ...}."""
        if self._session is None or self._loop is None or self._loop.is_closed():
            return {"error": f"Not connected to '{self.name}'."}
        if name not in self.tool_names:
            return {"error": f"Unknown tool '{name}'."}
        future = asyncio.run_coroutine_threadsafe(
            self._session.call_tool(name, args or {}), self._loop)
        try:
            return result_to_dict(future.result(timeout=self.timeout))
        except TimeoutError:
            future.cancel()
            return {"error": f"{name} took longer than {self.timeout:.0f}s."}
        except Exception as e:
            return {"error": f"{name} failed: {type(e).__name__}: {e}"}


def python_in_venv(project_dir: str) -> str:
    """The python.exe inside another project's .venv (Windows or Linux/macOS layout)."""
    for rel in (("Scripts", "python.exe"), ("bin", "python")):
        path = os.path.join(project_dir, ".venv", *rel)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"No .venv with Python found in {project_dir}")
