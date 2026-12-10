from dataclasses import dataclass

from training_suite.sophon_runtime import _string_arguments, _tool_validators


@dataclass(frozen=True)
class Call:
    id: str
    name: str
    arguments: dict


TOOLS = [{"type": "function", "function": {"name": "workspace_file", "parameters": {
    "type": "object", "properties": {"action": {"type": "string"}, "path": {"type": "string"},
                                     "content": {"type": "string"}, "lines": {"type": "array"}}}}}]


def test_decoded_json_returns_to_text_for_string_parameters():
    validators = _tool_validators(TOOLS)
    call = Call("1", "workspace_file", {"action": "write", "path": "notes.json", "content": {"text": "FALCON-88"},
                                        "lines": [1, 2]})
    fixed = _string_arguments(call, validators)
    assert fixed.arguments["content"] == '{"text": "FALCON-88"}'
    assert fixed.arguments["lines"] == [1, 2]
    assert next(validators["workspace_file"].iter_errors(fixed.arguments), None) is None


def test_untouched_call_is_returned_as_is():
    validators = _tool_validators(TOOLS)
    call = Call("1", "workspace_file", {"action": "read", "path": "a.txt"})
    assert _string_arguments(call, validators) is call
    assert _string_arguments(Call("2", "other", {"x": {}}), validators).arguments == {"x": {}}
