import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments/phosphor-prism/computer_use_eval"))
from teacher import next_raw  # noqa: E402
from teacher_solutions import solution  # noqa: E402
from train_tasks import episode  # noqa: E402


def test_every_computer_task_has_a_solution():
    cases = [episode(seed) for seed in range(3000, 3200)]
    assert all(solution(case) for case in cases if case["kind"] != "no_action")


def test_json_files_get_json_content_or_a_shell_append():
    for seed in range(3000, 3600):
        case = episode(seed)
        steps = solution(case) or []
        for step in steps:
            args = step.get("args", {})
            if step.get("call") == "workspace_file" and args.get("action") == "write" and args["path"].endswith(".json"):
                json.loads(args["content"])
            if step.get("call") == "workspace_file" and args.get("action") == "replace":
                assert not args["path"].endswith(".json")


def test_search_clicks_left_of_the_button_into_the_box():
    case = next(episode(s) for s in range(3000, 3400) if episode(s)["start"] == "/find.html")
    messages = [{"role": "user", "content": "x"}]
    for _ in range(2):  # screenshot round, then find_text round
        messages += [{"role": "assistant", "content": ""}, {"role": "tool", "name": "computer", "content": json.dumps(
            {"status": "ok", "data": {"matches": [{"text": "Search", "x": 76, "y": 28, "box": [56, 23, 96, 33]}, {"text": "[Search]", "x": 490, "y": 288, "box": [463, 279, 517, 298]}]}})}]
    raw = next_raw(case, messages)
    assert "<parameter=x>\n343\n" in raw and "<parameter=y>\n288\n" in raw
