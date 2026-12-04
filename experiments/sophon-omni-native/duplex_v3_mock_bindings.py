"""Bind the Full-Duplex-Bench v3 mocks without importing a transport."""

from inspect import signature

from jsonschema import Draft202012Validator


PROFILE_DELAY_S = {"fast": 0.125, "normal": 0.5, "slow": 2.0}


class ToolMockBindings:
    """Call the exact upstream mocks using the original wrapper defaults."""

    def __init__(self, definitions: list[dict], mocks: dict) -> None:
        self.validators = {tool["name"]: Draft202012Validator(tool["parameters"]) for tool in definitions}
        self.mocks = mocks
        self.mock_signatures = {name: signature(mock) for name, mock in mocks.items()}
        self.wrapper_defaults = {
            tool["name"]: {
                name: field["default"] for name, field in tool["parameters"]["properties"].items()
                if "default" in field
            }
            for tool in definitions
        }

    def mock_output(self, call: dict) -> dict:
        if call["schema_valid"]:
            name = call["function"]
            raw_args = call["args"]
            defaults = {key: value for key, value in self.wrapper_defaults[name].items() if key not in raw_args}
            dispatch_args = {**raw_args, **defaults}
            try:
                self.mock_signatures[name].bind(**dispatch_args)
            except TypeError:
                call["mock_signature_bound"] = False
            else:
                call["mock_signature_bound"] = True
                if defaults:
                    call["applied_defaults"] = defaults
                return self.mocks[name](**dispatch_args)
        return {"status": "error", "message": "Unknown tool or invalid arguments"}
