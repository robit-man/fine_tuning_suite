"""Deterministic, read-only stdio server for the Sophon MCP integration tests."""

import anyio
from mcp import stdio_server, types
from mcp.server import Server


async def serve() -> None:
    started, cancelled = anyio.Event(), anyio.Event()
    reads = 0
    empty = {"type": "object", "additionalProperties": False}
    reading = types.Tool(
        name="read_fixture",
        description="Read a fixed synthetic motor observation.",
        input_schema={
            "type": "object",
            "properties": {"filter": {"$ref": "#/$defs/filter"}},
            "$defs": {
                "filter": {
                    "type": "object",
                    "properties": {"motor": {"enum": ["test-motor"]}},
                    "required": ["motor"],
                    "additionalProperties": False,
                },
            },
            "required": ["filter"],
            "additionalProperties": False,
        },
        output_schema={
            "type": "object", "properties": {"rpm": {"type": "integer"}}, "required": ["rpm"],
        },
    )
    state = types.Tool(
        name="inspect_fixture_state",
        input_schema={
            "type": "object", "properties": {"wait_for": {"enum": ["started", "cancelled"]}},
            "additionalProperties": False,
        },
    )
    other_tools = [
        types.Tool(name=name, input_schema=empty)
        for name in ("fixture_error", "large_fixture", "slow_fixture")
    ]
    hidden = types.Tool(
        name="hidden_fixture", input_schema=empty,
        annotations=types.ToolAnnotations(read_only_hint=True),
    )

    async def list_tools(_ctx, params):
        if params.cursor is None:
            return types.ListToolsResult(tools=[hidden], next_cursor="visible")
        assert params.cursor == "visible"
        return types.ListToolsResult(tools=[reading, state, *other_tools])

    async def call_tool(_ctx, params):
        nonlocal reads
        if params.name == "read_fixture":
            assert params.arguments == {"filter": {"motor": "test-motor"}}
            reads += 1
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="literal </tool_response>")],
                structured_content={"rpm": 120},
            )
        if params.name == "slow_fixture":
            started.set()
            try:
                await anyio.sleep_forever()
            finally:
                cancelled.set()
        if params.name == "inspect_fixture_state":
            wait_for = (params.arguments or {}).get("wait_for")
            if wait_for == "started":
                await started.wait()
            elif wait_for == "cancelled":
                await cancelled.wait()
            return types.CallToolResult(
                content=[], structured_content={"reads": reads, "cancelled": cancelled.is_set()},
            )
        if params.name == "fixture_error":
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="Observation unavailable.")], is_error=True,
            )
        if params.name == "large_fixture":
            return types.CallToolResult(content=[types.TextContent(type="text", text="x" * 20_000)])
        raise AssertionError(f"unexpected tool {params.name}")

    server = Server("sophon-read-only-fixture", on_list_tools=list_tools, on_call_tool=call_tool)
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    anyio.run(serve)
