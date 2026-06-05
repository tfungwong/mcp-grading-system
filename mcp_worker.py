"""
mcp_worker.py – Persistent background MCP worker and session helpers.

Exports:
  - MCPWorker          : long-lived thread that holds one MCP stdio session.
  - run_mcp_session    : one-shot transient MCP session runner.
  - run_mcp_calls_with_worker : dispatch helper that prefers the worker.
"""
import asyncio
import json
import os
import queue
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import streamlit as st
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Transient one-shot session

def run_mcp_session(server_script: str, calls: list) -> list:
    """Run a sequence of MCP tool calls within one transient MCP session.

    ``calls`` is a list of (tool_name, arguments_dict).
    Returns list of raw response strings in the same order.
    """

    async def _session():
        server_path = Path(server_script)
        if not server_path.exists():
            return [json.dumps({"success": False,
                                "error": f"Server script not found: {server_script}"},
                               ensure_ascii=False)] * len(calls)

        server_params = StdioServerParameters(
            command=sys.executable,
            args=[str(server_path)],
            env=os.environ.copy(),
        )

        results = []
        try:
            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    for tool_name, args in calls:
                        resp = await session.call_tool(tool_name, arguments=args)
                        try:
                            text = resp.content[0].text
                        except Exception:
                            try:
                                text = resp[0].text
                            except Exception:
                                text = str(resp)
                        results.append(text)
        except Exception as e:
            return [json.dumps({"success": False, "error": str(e)},
                               ensure_ascii=False)] * len(calls)

        return results

    try:
        return asyncio.run(_session())
    except RuntimeError:
        import nest_asyncio
        nest_asyncio.apply()
        return asyncio.run(_session())


# Persistent worker

class MCPWorker:
    """Background thread that maintains a persistent MCP stdio client.

    Requests are dicts on ``self.queue`` with keys:
      - tool   : tool name string (or '__PING__' / '__STOP__')
      - args   : arguments dict or None
      - event  : threading.Event set when result is ready
      - result : filled by worker
    """

    def __init__(self, server_script: str):
        self.server_script = server_script
        self.queue: "queue.Queue[dict]" = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.log: "deque[str]" = deque(maxlen=1000)
        self._log_lock = threading.Lock()

    # Logging

    def _log(self, msg: str):
        entry = datetime.utcnow().isoformat() + "Z - " + msg
        with self._log_lock:
            try:
                self.log.append(entry)
            except Exception:
                pass

    def get_logs(self, n: int = 200) -> list:
        with self._log_lock:
            return list(self.log)[-n:]

    # Lifecycle

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._thread_main, daemon=True)
        self._thread.start()
        self._log("MCPWorker.start() called")

    def stop(self, timeout: float = 5.0):
        self._stop_event.set()
        try:
            self.queue.put_nowait({"tool": "__STOP__", "args": None,
                                   "event": threading.Event()})
        except Exception:
            pass
        if self._thread:
            self._thread.join(timeout)
        self._log("MCPWorker.stop() called")

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # API

    def call(self, tool: str, args: dict | None, timeout: float = 300.0) -> str:
        ev = threading.Event()
        req = {"tool": tool, "args": args, "event": ev, "result": None}
        self.queue.put(req)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if ev.wait(timeout=1.0):
                break
            # Worker thread died while we were waiting — fail fast
            if not self.is_alive():
                req["result"] = json.dumps(
                    {"success": False,
                     "error": "MCP worker thread died unexpectedly"},
                    ensure_ascii=False,
                )
                break
        else:
            # Timed out
            if req["result"] is None:
                req["result"] = json.dumps(
                    {"success": False,
                     "error": f"MCP tool '{tool}' timed out after {timeout}s"},
                    ensure_ascii=False,
                )
        return req.get("result")

    # Internal

    def _thread_main(self):
        try:
            asyncio.run(self._main_loop())
        except Exception:
            self._log(f"_thread_main exception: {sys.exc_info()[0]}")

    async def _main_loop(self):
        server_path = Path(self.server_script)
        if not server_path.exists():
            while not self.queue.empty():
                try:
                    req = self.queue.get_nowait()
                    req["result"] = json.dumps(
                        {"success": False,
                         "error": f"Server script not found: {self.server_script}"},
                        ensure_ascii=False)
                    req["event"].set()
                except queue.Empty:
                    break
            return

        server_params = StdioServerParameters(
            command=sys.executable,
            args=[str(server_path)],
            env=os.environ.copy(),
        )

        try:
            self._log(f"Server script found: {self.server_script}")
            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()

                    while not self._stop_event.is_set():
                        try:
                            req = await asyncio.to_thread(self.queue.get)
                        except Exception:
                            continue

                        if not isinstance(req, dict):
                            continue

                        tool = req.get("tool")
                        args = req.get("args")

                        if tool == "__STOP__":
                            req["result"] = json.dumps({"success": True, "stopped": True})
                            req["event"].set()
                            break

                        try:
                            if tool == "__PING__":
                                await session.send_ping()
                                out = json.dumps({"success": True, "pong": True})
                            else:
                                resp = await session.call_tool(tool, arguments=args)
                                try:
                                    out = resp.content[0].text
                                except Exception:
                                    try:
                                        out = resp[0].text
                                    except Exception:
                                        out = str(resp)
                        except Exception as e:
                            err_str = str(e)
                            if not err_str:
                                # Connection-type error with empty message
                                # (e.g. anyio.EndOfStream) — server subprocess died.
                                # Break out so the thread actually dies and
                                # is_alive() returns False → caller can restart.
                                self._log(
                                    "Connection error (empty exception) — "
                                    "server likely died. Breaking main loop."
                                )
                                req["result"] = json.dumps(
                                    {"success": False,
                                     "error": "MCP server connection lost"},
                                    ensure_ascii=False,
                                )
                                try:
                                    req["event"].set()
                                except Exception:
                                    pass
                                break
                            out = json.dumps(
                                {"success": False, "error": err_str},
                                ensure_ascii=False,
                            )

                        req["result"] = out
                        try:
                            req["event"].set()
                        except Exception:
                            pass

        except Exception:
            while not self.queue.empty():
                try:
                    req = self.queue.get_nowait()
                    req["result"] = json.dumps(
                        {"success": False,
                         "error": "Failed to start MCP server/process"},
                        ensure_ascii=False)
                    req["event"].set()
                except queue.Empty:
                    break

# Dispatch helper

def run_mcp_calls_with_worker(server_script: str, calls: list) -> list:
    """Use the persistent worker when available, fall back to transient session."""
    results = []
    worker: MCPWorker | None = st.session_state.get("mcp_worker")

    if 'mcp_global_log' not in st.session_state:
        st.session_state.mcp_global_log = []

    def _glog(msg: str):
        try:
            st.session_state.mcp_global_log.append(
                datetime.utcnow().isoformat() + "Z - " + msg)
        except Exception:
            pass

    if not worker or not worker.is_alive():
        _glog(f"Fallback to transient MCP session for {len(calls)} calls")
        results = run_mcp_session(server_script, calls)
        _glog("transient session finished")
        return results

    for tool_name, args in calls:
        _glog(f"queuing tool: {tool_name}")
        res = worker.call(tool_name, args)
        _glog(f"result for: {tool_name} -> {str(res)[:1000]}")
        results.append(res)

    return results
