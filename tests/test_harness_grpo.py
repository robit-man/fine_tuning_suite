from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from training_suite.cli import build_parser
from training_suite.training.harness_grpo import (
    HarborSplitFactory,
    build_plan,
    load_selection,
    rollout_reward,
)


def test_plan_keeps_published_policy_and_capture_settings(tmp_path):
    selection = tmp_path / "selected.json"
    selection.write_text('{"maintenance": [4, 2], "regression": [9]}')
    output = tmp_path / "output"
    args = build_parser().parse_args(
        [
            "pi-grpo",
            "plan",
            "--selection",
            str(selection),
            "--output-dir",
            str(output),
        ]
    )

    plan = build_plan(args)

    assert not output.exists()
    assert plan["harbor"]["selection"] == {"maintenance": [4, 2], "regression": [9]}
    assert plan["harbor"]["reward_key"] == "correctness,reward"
    assert plan["harbor"]["minimum_server_sessions"] == 9
    assert plan["training"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert plan["training"]["token_budget"] == 65536
    assert plan["training"]["gradient_accumulation_steps"] == 16
    assert plan["training"]["num_generations"] == 8
    assert plan["training"]["max_staleness"] == 16
    engine = plan["engine"]["command"]
    assert engine[engine.index("--max-loras") + 1] == "18"
    assert "--return-tokens-as-token-ids" in engine
    assert plan["lora"]["r"] == 32 and plan["lora"]["lora_alpha"] == 64


@pytest.mark.parametrize(
    "config", [[], {}, {"main": []}, {"main": [1, 1]}, {"main": [True]}, {"main": [-1]}]
)
def test_selection_rejects_empty_invalid_and_duplicate_tasks(tmp_path, config):
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps(config))

    with pytest.raises(ValueError):
        load_selection(path)


@pytest.mark.parametrize(
    ("score", "count", "expected"),
    [
        (None, 0, None),
        (float("nan"), 0, None),
        (0.4, 1, 0.4),
        (1.0, None, 1.0),
        (1.0, 0, 1.1),
        (1.0, 3, 1.08),
        (1.0, 25, 1.0),
    ],
)
def test_efficiency_reward_requires_verified_success(score, count, expected):
    result = rollout_reward(
        SimpleNamespace(env_reward=score, tool_call_count=count, timed_out=True)
    )

    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


def test_factory_routes_split_and_latest_policy_without_changing_the_prompt(
    tmp_path, monkeypatch
):
    class FakeHarbor:
        def __init__(self, server_url, *, split, model, indices, sampling, **settings):
            self.split = split
            self.model = model
            self.indices = indices
            self.sampling = sampling
            self._env = None

        def prompt_rows(self):
            return [
                {
                    "task_index": index,
                    "prompt": [{"role": "user", "content": f"{self.split}: {index}"}],
                }
                for index in self.indices
            ]

        def create(self, task, seed=None, episode_id=None):
            return self.split, self.model, task, seed, episode_id, self.sampling

    module = ModuleType("harbor_env.harness")
    module.HarborSessionFactory = FakeHarbor
    module._instruction_of = lambda task: task[-1]["content"]
    monkeypatch.setitem(sys.modules, "harbor_env", ModuleType("harbor_env"))
    monkeypatch.setitem(sys.modules, "harbor_env.harness", module)
    selection = tmp_path / "selected.json"
    selection.write_text('{"first": [1], "second": [1]}')
    args = build_parser().parse_args(
        [
            "pi-grpo",
            "plan",
            "--selection",
            str(selection),
            "--output-dir",
            str(tmp_path / "run"),
        ]
    )
    factory = HarborSplitFactory(build_plan(args), sampling={"temperature": 0.8})
    factory.model = "latest-lora-version"

    second = next(row for row in factory.rows if row["task_split"] == "second")
    prompt = second["prompt"]
    assert factory.create(prompt, seed=7, episode_id="trial") == (
        "second",
        "latest-lora-version",
        prompt,
        7,
        "trial",
        {"temperature": 0.8},
    )
