import json

from PIL import Image

from training_suite.tool_screenshots import attach_tool_screenshot


def tool(path):
    return {"role": "tool", "tool_call_id": "c", "name": "computer",
            "content": json.dumps({"status": "ok", "data": {"screenshot": {"path": str(path)}}})}


def test_newest_current_turn_screenshot_becomes_an_image(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOSPHOR_SCREENSHOT_DIR", str(tmp_path))
    old, new = tmp_path / "old.png", tmp_path / "new.png"
    Image.new("RGB", (8, 6)).save(old)
    Image.new("RGB", (4, 3), "white").save(new)
    messages = [{"role": "user", "content": "earlier"}, tool(old), {"role": "user", "content": "now"}, tool(old),
                {"role": "assistant", "content": ""}, tool(new)]
    attached, index = attach_tool_screenshot(messages, 2)
    assert index == 5 and attached[3] is messages[3]
    text, image = attached[5]["content"]
    assert text == {"type": "text", "text": messages[5]["content"]}
    assert image["type"] == "image" and image["image"].size == (4, 3)


def test_screenshots_outside_the_folder_or_turn_are_ignored(tmp_path, monkeypatch):
    folder = tmp_path / "shots"
    folder.mkdir()
    monkeypatch.setenv("PHOSPHOR_SCREENSHOT_DIR", str(folder))
    outside = tmp_path / "outside.png"
    Image.new("RGB", (4, 3)).save(outside)
    messages = [{"role": "user", "content": "now"}, tool(outside)]
    assert attach_tool_screenshot(messages, 0) == (messages, None)
    inside = folder / "a.png"
    Image.new("RGB", (4, 3)).save(inside)
    assert attach_tool_screenshot([tool(inside), {"role": "user", "content": "later"}], 1)[1] is None
