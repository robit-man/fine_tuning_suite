"""Expose the pinned Full-Duplex-Bench v3 mocks over local MCP stdio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anyio
from mcp import stdio_server, types
from mcp.server import Server

from duplex_v3_mock_bindings import PROFILE_DELAY_S, ToolMockBindings
from prepare_duplex_v3 import load_upstream


def create_server(definitions, mocks, delay: float) -> Server:
    bindings = ToolMockBindings(definitions, mocks)

    async def list_tools(_context, _params):
        return types.ListToolsResult(tools=[
            types.Tool(name=tool["name"], description=tool["description"], input_schema=tool["parameters"])
            for tool in definitions
        ])

    async def call_tool(_context, params):
        arguments = params.arguments or {}
        schema = bindings.validators.get(params.name)
        call = {
            "function": params.name, "args": arguments,
            "schema_valid": schema is not None and schema.is_valid(arguments),
        }
        await anyio.sleep(delay)
        output = bindings.mock_output(call)
        return types.CallToolResult(
            content=[], structured_content=output, is_error=output.get("status") == "error",
        )

    return Server("sophon-native-duplex-v3-mocks", on_list_tools=list_tools, on_call_tool=call_tool)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--latency-config", type=Path, required=True)
    args = parser.parse_args()
    settings = json.loads(args.latency_config.read_text())
    if not isinstance(settings, dict) or set(settings) != {"latency_profile"} or settings["latency_profile"] not in PROFILE_DELAY_S:
        parser.error("invalid v3 local tool latency profile")
    _, definitions, mocks = load_upstream(args.source.resolve(strict=True))
    server = create_server(definitions, mocks, PROFILE_DELAY_S[settings["latency_profile"]])
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    anyio.run(main)
