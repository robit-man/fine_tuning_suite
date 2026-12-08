"""Serve fixed, read-only holdout tools on local MCP stdio."""

from __future__ import annotations

TOOL_TABLES = {
    "get_weather": (
        "Read simulated current weather for the city actually spoken by the user.", "city",
        {"boston": {"temperature_c": 11, "conditions": "fog"},
         "lisbon": {"temperature_c": 24, "conditions": "clear skies"},
         "baltimore": {"temperature_c": 13, "conditions": "steady drizzle"},
         "prague": {"temperature_c": 8, "conditions": "light snow"}},
    ),
    "lookup_site": (
        "Look up a named public site. Return its registered site code and district.", "name",
        {"chestnut gallery": {"site_code": "amber-finch", "district": "North Harbor"},
         "maple history center": {"site_code": "linen-wren", "district": "Old Market"},
         "linden science museum": {"site_code": "copper-heron", "district": "River Quarter"},
         "coral reading room": {"site_code": "violet-lark", "district": "South Wharf"}},
    ),
    "get_opening_hours": (
        "Read the opening time using the site code previously returned by lookup_site.", "site_code",
        {"copper-heron": {"opening_time": "10:30 AM"}, "violet-lark": {"opening_time": "9:15 AM"}},
    ),
}


def load_venue_catalog(path):
    import json

    records = json.loads(path.read_text())["venues"]
    sites, hours = TOOL_TABLES["lookup_site"][2], TOOL_TABLES["get_opening_hours"][2]
    added_sites, added_hours = {}, {}
    for row in records:
        if (set(row) != {"name", "site_code", "district", "opening_time"}
                or not all(isinstance(value, str) and value.strip() == value and value for value in row.values())):
            raise ValueError("invalid local venue fixture record")
        name, code = row["name"].casefold(), row["site_code"].casefold()
        if name in sites or name in added_sites or code in hours or code in added_hours:
            raise ValueError("venue catalog collides with an existing fixture")
        added_sites[name] = {"site_code": code, "district": row["district"]}
        added_hours[code] = {"opening_time": row["opening_time"]}
    sites.update(added_sites)
    hours.update(added_hours)


async def list_tools(_context, _params):
    from mcp import types

    return types.ListToolsResult(tools=[
        types.Tool(name=name, description=description, input_schema={
            "type": "object", "properties": {arg: {"type": "string"}},
            "required": [arg], "additionalProperties": False,
        }) for name, (description, arg, _) in TOOL_TABLES.items()
    ])


async def call_tool(_context, params):
    from mcp import types

    table = TOOL_TABLES.get(params.name)
    arguments = params.arguments or {}
    if table is not None:
        _, arg, data = table
        if arguments.keys() == {arg} and isinstance(arguments[arg], str):
            value = data.get(arguments[arg].strip().casefold())
            if value is not None:
                return types.CallToolResult(content=[], structured_content=value)
    return types.CallToolResult(content=[types.TextContent(type="text", text="No matching fixture.")], is_error=True)


async def main():
    from mcp import stdio_server
    from mcp.server import Server

    server = Server("sophon-heldout-tools", on_list_tools=list_tools, on_call_tool=call_tool)
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    import anyio

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venue-catalog", type=Path)
    args = parser.parse_args()
    if args.venue_catalog is not None:
        load_venue_catalog(args.venue_catalog)
    anyio.run(main)
