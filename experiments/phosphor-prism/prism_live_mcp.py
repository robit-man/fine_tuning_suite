"""Expose the workstation clock and arithmetic to the native Prism conversation."""

from datetime import datetime
import math
import operator
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import anyio
from mcp import stdio_server, types
from mcp.server import Server

OPERATIONS = {
    "add": operator.add, "subtract": operator.sub, "multiply": operator.mul, "divide": operator.truediv,
}


async def list_tools(_context, _params):
    return types.ListToolsResult(tools=[
        types.Tool(
            name="get_current_datetime",
            description="Read the exact current date, weekday and time from the workstation clock.",
            input_schema={"type": "object", "additionalProperties": False, "properties": {
                "timezone": {"type": "string", "description": "Optional IANA timezone. Default is local time."},
            }},
        ),
        types.Tool(
            name="calculate",
            description="Compute one arithmetic operation. Use further calls on returned results for multiple steps.",
            input_schema={"type": "object", "additionalProperties": False, "required": ["operation", "a", "b"],
                          "properties": {
                              "operation": {"type": "string", "enum": list(OPERATIONS)},
                              "a": {"type": "number"}, "b": {"type": "number"},
                          }},
        ),
    ])


async def call_tool(_context, params):
    args = params.arguments or {}
    try:
        if params.name == "get_current_datetime":
            zone = args.get("timezone")
            instant = datetime.now(ZoneInfo(zone)) if zone else datetime.now().astimezone()
            payload = {"datetime": instant.isoformat(timespec="seconds"),
                       "weekday": instant.strftime("%A"), "timezone": instant.tzname()}
        elif params.name == "calculate":
            a, b = args["a"], args["b"]
            if type(a) not in (int, float) or type(b) not in (int, float):
                raise ValueError("Both operands must be numbers.")
            result = OPERATIONS[args["operation"]](a, b)
            if not math.isfinite(result):
                raise ValueError("The result is outside the supported numeric range.")
            payload = {"result": result}
        else:
            raise ValueError("Unknown tool.")
    except (KeyError, TypeError, ValueError, ArithmeticError, ZoneInfoNotFoundError) as error:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=str(error))], is_error=True,
        )
    return types.CallToolResult(content=[], structured_content=payload)


async def main():
    server = Server("phosphor-prism-workstation", on_list_tools=list_tools, on_call_tool=call_tool)
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    anyio.run(main)
