"""Connect an operator-configured local MCP server to committed Sophon turns."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from threading import Event
from typing import Any

import anyio
from anyio.from_thread import BlockingPortal, start_blocking_portal
from mcp import Client, MCPError, StdioServerParameters
from mcp.types import REQUEST_TIMEOUT
from pydantic import ValidationError

from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
from training_suite.sophon_runtime import (
    NativeSpeechFailure,
    NativeSpeechFrame,
    NativeToolResult,
    NativeTurnRuntime,
    _tool_validators,
)

_CONTROL_MARKUP = re.compile(r"<\||</?(?:tools|tool_call|tool_response|think)\b", re.IGNORECASE)


async def _discover(client: Client, allowed: frozenset[str], timeout_s: float) -> dict[str, dict]:
    definitions = {}
    cursor = None
    seen_cursors = set()
    with anyio.fail_after(timeout_s):
        for _ in range(64):
            page = await client.list_tools(cursor=cursor)
            for tool in page.tools:
                if tool.name not in allowed:
                    continue
                if tool.name in definitions:
                    raise ValueError(f"duplicate allowlisted MCP tool {tool.name!r}")
                definition = {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.input_schema,
                    },
                }
                if _CONTROL_MARKUP.search(json.dumps(definition, allow_nan=False)):
                    raise ValueError(f"control markup in MCP descriptor for {tool.name!r}")
                definitions[tool.name] = definition
            cursor = page.next_cursor
            if cursor is None:
                break
            if cursor in seen_cursors:
                raise ValueError("MCP tool discovery repeated a pagination cursor")
            seen_cursors.add(cursor)
        else:
            raise ValueError("MCP tool discovery exceeded the page limit")
    if missing := allowed - definitions.keys():
        raise ValueError(f"allowlisted MCP tools were not discovered: {', '.join(sorted(missing))}")
    _tool_validators(list(definitions.values()))
    return definitions


async def _cancel_when_signaled(cancelled: Event, scope: anyio.CancelScope) -> None:
    while not cancelled.is_set():
        await anyio.sleep(0.025)
    scope.cancel()


class LocalMCPTools:
    """A fixed discovery snapshot for one local MCP connection."""

    def __init__(self, client: Client, portal: BlockingPortal, definitions: dict[str, dict]):
        self._client = client
        self._portal = portal
        self._definitions = definitions
        self._active_calls: dict[anyio.CancelScope, anyio.Event] = {}
        self._closing = False

    @property
    def definitions(self) -> list[dict]:
        """Return the discovered allowlist in the native function schema format."""
        return deepcopy(list(self._definitions.values()))

    def run_committed_turn(
        self, runtime: NativeTurnRuntime, messages: Sequence[dict], **options: Any,
    ) -> Iterator[NativeAssistantTurn | NativeToolResult | NativeSpeechFrame | NativeSpeechFailure]:
        yield from runtime.run_committed_turn(
            messages, tools=self.definitions, dispatch=self._dispatch, **options,
        )

    def _dispatch(self, call: NativeToolCall, cancelled: Event) -> NativeToolResult:
        if call.name not in self._definitions:
            raise ValueError("MCP tool is outside the discovered allowlist")
        return self._portal.call(self._invoke, call, cancelled)

    async def _invoke(self, call: NativeToolCall, cancelled: Event) -> NativeToolResult:
        if self._closing or cancelled.is_set():
            return NativeToolResult(call, "cancelled", None)
        scope, done = anyio.CancelScope(), anyio.Event()
        self._active_calls[scope] = done
        try:
            with scope:
                async with anyio.create_task_group() as watchers:
                    watchers.start_soon(_cancel_when_signaled, cancelled, scope)
                    try:
                        result = await self._request(call)
                    finally:
                        watchers.cancel_scope.cancel()
                if not scope.cancel_called and not cancelled.is_set():
                    return result
            return NativeToolResult(call, "cancelled", None)
        finally:
            del self._active_calls[scope]
            done.set()

    async def _request(self, call: NativeToolCall) -> NativeToolResult:
        try:
            # The session sends one request and leaves input-required responses and
            # changed schemas for the caller to handle on a subsequent committed turn.
            result = await self._client.session.call_tool(call.name, call.arguments)
        except MCPError as exc:
            message = "MCP tool request timed out" if exc.code == REQUEST_TIMEOUT else "MCP tool request failed"
            return NativeToolResult(call, "error", {"message": message})
        except (OSError, RuntimeError, ValidationError):
            return NativeToolResult(call, "error", {"message": "MCP tool response could not be processed"})

        try:
            data = {
                "content": [block.model_dump(mode="json", by_alias=True, exclude_none=True) for block in result.content],
            }
            if "structured_content" in result.model_fields_set:
                data["structuredContent"] = result.structured_content
            native = NativeToolResult(call, "error" if result.is_error else "ok", data)
            native.as_message()
            return native
        except (RecursionError, ValueError):
            return NativeToolResult(call, "error", {"message": "MCP tool response exceeds the native result limits"})

    async def _close(self) -> None:
        self._closing = True
        calls = tuple(self._active_calls.items())
        for scope, _ in calls:
            scope.cancel()
        for _, done in calls:
            await done.wait()


@contextmanager
def open_local_mcp_tools(
    server: StdioServerParameters, *, allowlist: Collection[str], request_timeout_s: float = 20.0,
) -> Iterator[LocalMCPTools]:
    """Discover explicit tool names and keep their stdio session open for native turns.

    The application configures the server command, its sandbox and scope. The
    discovered descriptions and annotations have no authority to permit tools.
    """
    if not isinstance(server, StdioServerParameters):
        raise TypeError("a local MCP stdio server configuration is required")
    if isinstance(allowlist, str) or not allowlist or any(
        not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name) for name in allowlist
    ):
        raise ValueError("an explicit allowlist of valid MCP tool names is required")
    if not 0 < request_timeout_s <= 300:
        raise ValueError("invalid MCP request timeout")
    allowed = frozenset(allowlist)

    with start_blocking_portal(name="sophon-mcp") as portal, ExitStack() as cleanup:
        connection = portal.wrap_async_context_manager(Client(server, read_timeout_seconds=request_timeout_s, cache=None))
        client = connection.__enter__()
        # The SDK owns background tasks; close them without wrapping errors
        # from the synchronous caller in the SDK's task-group exceptions.
        cleanup.callback(connection.__exit__, None, None, None)
        definitions = portal.call(_discover, client, allowed, request_timeout_s)
        tools = LocalMCPTools(client, portal, definitions)
        cleanup.callback(portal.call, tools._close)
        yield tools
