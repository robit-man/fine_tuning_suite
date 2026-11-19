"""The pi harness recipe backed by OpenEnv, vLLM and TRL AsyncGRPO."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shlex
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit


TRL_REVISION = "b2686bf5c300756cdf878b84f83a48f794e2fb94"
OPENENV_TAG = "v0.7.0"
OPENENV_REVISION = "20d780889bd391cf9810b67912389f4d2228dfd6"
TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
SOURCE = "https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted"


def load_selection(path: Path) -> dict[str, list[int]]:
    """Load reviewed Harbor split names and task indices without selecting other tasks."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError(
            "selection must map Harbor split names to lists of task indices"
        )
    for split, indices in data.items():
        if not split.strip() or not isinstance(indices, list) or not indices:
            raise ValueError(
                "each selected split needs a name and at least one task index"
            )
        if any(type(index) is not int or index < 0 for index in indices):
            raise ValueError(f"{split}: indices must be nonnegative integers")
        if len(set(indices)) != len(indices):
            raise ValueError(f"{split}: duplicate task indices")
    return data


def rollout_reward(
    outcome, *, efficiency_weight: float = 0.1, tool_budget: int = 15
) -> float | None:
    """Score a verified rollout, keeping unavailable verifiers out of the baseline."""
    reward = outcome.env_reward
    if reward is None or not math.isfinite(reward):
        return None
    count = outcome.tool_call_count
    if reward >= 1 and count is not None and count >= 0:
        reward += efficiency_weight * max(0.0, 1.0 - count / tool_budget)
    return float(reward)


def build_plan(args: argparse.Namespace) -> dict:
    selection = load_selection(args.selection)
    for url in (args.server, args.vllm_url):
        parsed = urlsplit(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
        ):
            raise ValueError(
                "server and vLLM URLs must be HTTP(S) endpoints without embedded credentials"
            )
        if parsed.query or parsed.fragment:
            raise ValueError("server and vLLM URLs must have no query or fragment")
    if urlsplit(args.vllm_url).path not in {"", "/"}:
        raise ValueError("vLLM requires its server origin, without /v1")
    if not 0 < args.max_completion_length <= args.token_budget <= args.max_model_len:
        raise ValueError(
            "completion length, token budget and model context must be positive and in ascending order"
        )
    if (
        not math.isfinite(args.efficiency_weight)
        or not 0 <= args.efficiency_weight <= 1
    ):
        raise ValueError("efficiency weight must be between zero and one")
    engine = urlsplit(args.vllm_url)
    engine_command = [
        "vllm",
        "serve",
        args.model,
        "--host",
        args.engine_bind,
        "--port",
        str(engine.port or (443 if engine.scheme == "https" else 80)),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(args.max_model_len),
        "--language-model-only",
        "--enable-prefix-caching",
        "--mamba-cache-mode",
        "align",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_xml",
        "--reasoning-parser",
        "qwen3",
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--weight-transfer-config",
        '{"backend":"nccl"}',
        "--enable-lora",
        "--max-lora-rank",
        "32",
        "--max-loras",
        str(args.max_staleness + 2),
    ]
    return {
        "format": "pi-async-grpo-v1",
        "source": SOURCE,
        "upstream": {
            "trl": TRL_REVISION,
            "openenv": OPENENV_REVISION,
            "openenv_release": OPENENV_TAG,
        },
        "model": args.model,
        "openenv": args.server.rstrip("/"),
        "vllm": args.vllm_url.rstrip("/"),
        "engine": {
            "command": engine_command,
            "environment": {
                "VLLM_SERVER_DEV_MODE": "1",
                "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1",
            },
        },
        "harbor": {
            "selection": selection,
            "harness": "pi",
            "sandbox": args.sandbox,
            "agent_timeout_sec": 1800,
            "agent_step_limit": 50,
            "reward_key": "correctness,reward",
            "minimum_server_sessions": args.concurrent + 1,
        },
        "reward": {"efficiency_weight": args.efficiency_weight, "tool_budget": 15},
        "lora": {"r": 32, "lora_alpha": 64, "target_modules": list(TARGET_MODULES)},
        "training": {
            "output_dir": str(args.output_dir.resolve()),
            "vllm_server_base_url": args.vllm_url.rstrip("/"),
            "max_steps": args.steps,
            "learning_rate": 2e-5,
            "gradient_accumulation_steps": args.microbatches,
            "per_device_train_batch_size": 1,
            "token_budget": args.token_budget,
            "num_generations": 8,
            "max_concurrent_rollouts": args.concurrent,
            "max_staleness": args.max_staleness,
            "max_completion_length": args.max_completion_length,
            "temperature": 0.8,
            "top_p": 1.0,
            "top_k": -1,
            "chat_template_kwargs": {"enable_thinking": False},
            "dtype": "bfloat16",
            "bf16": True,
            "activation_checkpointing": True,
            "activation_checkpointing_kwargs": {"use_reentrant": False},
            "optim": "adamw_torch",
            "save_strategy": "steps",
            "save_steps": args.save_steps,
            "save_total_limit": 3,
            "logging_steps": 1,
            "report_to": "none",
            "seed": 0,
        },
    }


class HarborSplitFactory:
    """Route each prompt to its original split and the latest policy adapter."""

    def __init__(self, plan: dict, sampling: dict | None = None):
        from harbor_env.harness import HarborSessionFactory

        self.model = plan["model"]
        harbor = plan["harbor"]
        self.routes = {}
        self.rows = []
        for split, indices in harbor["selection"].items():
            factory = HarborSessionFactory(
                plan["openenv"],
                split=split,
                harness=harbor["harness"],
                sandbox=harbor["sandbox"],
                llm_url=plan["vllm"],
                model=self.model,
                reward_key=harbor["reward_key"],
                agent_timeout_sec=harbor["agent_timeout_sec"],
                agent_step_limit=harbor["agent_step_limit"],
                indices=indices,
                sampling=sampling,
            )
            try:
                rows = factory.prompt_rows()
            finally:
                # OpenEnv 0.7.0 has no public close hook for its metadata connection.
                if factory._env is not None:
                    factory._env.close()
                    factory._env = None
            if {row["task_index"] for row in rows} != set(indices) or len(rows) != len(
                indices
            ):
                raise ValueError(f"Harbor returned different task indices for {split}")
            for row in rows:
                prompt = row["prompt"][-1]["content"]
                key = prompt.strip()
                if not key or key in self.routes:
                    raise ValueError(
                        f"empty or duplicate task instruction in split {split!r}"
                    )
                self.routes[key] = factory
                self.rows.append(dict(row, task_split=split))
        random.Random(0).shuffle(self.rows)

    def create(self, task, seed=None, episode_id=None):
        from harbor_env.harness import _instruction_of

        factory = self.routes[_instruction_of(task).strip()]
        factory.model = self.model
        return factory.create(task, seed=seed, episode_id=episode_id)


def train_worker(plan_path: Path, ready: Path) -> None:
    from functools import partial

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback
    from trl import AsyncGRPOConfig
    from trl.experimental.async_grpo.openenv_harness import HarnessAsyncGRPOTrainer

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    factory = partial(HarborSplitFactory, plan)
    dataset = Dataset.from_list(factory().rows)

    class ReadyCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kwargs):
            if not any(parameter.is_cuda for parameter in model.parameters()):
                raise RuntimeError("AsyncGRPO trainer model has no CUDA residency")
            ready.write_text(
                json.dumps({"pid": os.getpid(), "model": plan["model"]}),
                encoding="utf-8",
            )

    trainer = HarnessAsyncGRPOTrainer(
        model=plan["model"],
        harness_session_factory=factory,
        args=AsyncGRPOConfig(**plan["training"]),
        train_dataset=dataset,
        processing_class=AutoTokenizer.from_pretrained(plan["model"]),
        rollout_reward_fn=partial(rollout_reward, **plan["reward"]),
        peft_config=LoraConfig(task_type="CAUSAL_LM", **plan["lora"]),
        callbacks=[ReadyCallback()],
    )
    trainer.train()
    trainer.save_model()
    output = Path(plan["training"]["output_dir"])
    if (
        not (output / "adapter_config.json").is_file()
        or not (output / "adapter_model.safetensors").is_file()
    ):
        raise RuntimeError("trainer did not save the expected PEFT adapter files")


def verify_checkout(path: Path, revision: str) -> Path:
    root = path.resolve()
    head = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != revision:
        raise ValueError(f"{root} must be checked out at {revision}")
    return root


def launch(args: argparse.Namespace, plan: dict) -> None:
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", args.trainer_gpu):
        raise ValueError("--trainer-gpu must be one GPU UUID")
    trl = verify_checkout(args.trl_source, TRL_REVISION)
    if args.expected_duration < 0:
        raise ValueError("--expected-duration cannot be negative")
    openenv = verify_checkout(args.openenv_source, OPENENV_REVISION)
    discovery = subprocess.run(
        ["docker", "gpu", "discover"], check=True, capture_output=True, text=True
    )
    selection = json.loads(discovery.stdout)
    print(
        json.dumps(
            {
                "warnings": selection.get("warnings", []),
                "active_leases": selection.get("active_leases", []),
            }
        ),
        flush=True,
    )
    if args.trainer_gpu not in selection.get("selected_gpu_ids", []):
        raise ValueError(
            f"GPU {args.trainer_gpu} is outside the broker's selected scope"
        )

    output = Path(plan["training"]["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"choose an empty output directory: {output}")
    plan_path = output / "recipe.json"
    ready = output / ".gpu-ready"
    with plan_path.open("x", encoding="utf-8") as handle:
        json.dump(plan, handle, indent=2)
        handle.write("\n")

    environment = dict(os.environ)
    source_paths = [str(trl), str(openenv / "src"), str(openenv / "envs")]
    if inherited := environment.get("PYTHONPATH"):
        source_paths.append(inherited)
    environment["PYTHONPATH"] = os.pathsep.join(source_paths)
    command = [
        "docker",
        "gpu",
        "run",
        "--owner",
        "fine-tuning-suite/pi-async-grpo",
        "--justification",
        "Train a pi LoRA adapter with AsyncGRPO",
        "--expected-duration",
        str(args.expected_duration),
        "--gpu",
        args.trainer_gpu,
        "--ready-command",
        f"test -s {shlex.quote(str(ready))}",
        "--ready-timeout",
        str(args.ready_timeout),
        sys.executable,
        "-m",
        "training_suite.training.harness_grpo",
        str(plan_path),
        str(ready),
    ]
    try:
        subprocess.run(command, env=environment, check=True)
    finally:
        ready.unlink(missing_ok=True)


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _run_cli(args: argparse.Namespace) -> None:
    try:
        plan = build_plan(args)
        if args.pi_action == "plan":
            print(json.dumps(plan, indent=2))
        else:
            launch(args, plan)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"pi-grpo: {error}") from error


def add_command(commands) -> None:
    parser = commands.add_parser(
        "pi-grpo", help="Plan or run pi harness AsyncGRPO LoRA training"
    )
    actions = parser.add_subparsers(dest="pi_action", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default="Qwen/Qwen3.8-27B")
    common.add_argument(
        "--selection",
        required=True,
        type=Path,
        help="JSON object mapping Harbor splits to reviewed indices",
    )
    common.add_argument(
        "--server", default="http://127.0.0.1:8200", help="OpenEnv Harbor server"
    )
    common.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    common.add_argument("--engine-bind", default="127.0.0.1")
    common.add_argument("--sandbox", default="hf-sandbox")
    common.add_argument("--output-dir", required=True, type=Path)
    common.add_argument("--steps", default=160, type=_positive)
    common.add_argument("--microbatches", default=16, type=_positive)
    common.add_argument("--token-budget", default=65536, type=_positive)
    common.add_argument("--max-model-len", default=131072, type=_positive)
    common.add_argument("--max-completion-length", default=16384, type=_positive)
    common.add_argument("--max-staleness", default=16, type=_positive)
    common.add_argument("--concurrent", default=8, type=_positive)
    common.add_argument("--efficiency-weight", default=0.1, type=float)
    common.add_argument("--save-steps", default=50, type=_positive)
    actions.add_parser(
        "plan",
        parents=[common],
        help="Print the recipe and engine command without starting CUDA",
    ).set_defaults(func=_run_cli)
    train = actions.add_parser(
        "train",
        parents=[common],
        help="Train against existing OpenEnv and vLLM servers",
    )
    train.add_argument("--trl-source", type=Path, required=True)
    train.add_argument("--openenv-source", type=Path, required=True)
    train.add_argument(
        "--trainer-gpu",
        required=True,
        help="GPU UUID reserved separately from the vLLM server",
    )
    train.add_argument("--expected-duration", type=int, default=0)
    train.add_argument("--ready-timeout", type=_positive, default=1800)
    train.set_defaults(func=_run_cli)


if __name__ == "__main__":
    private = argparse.ArgumentParser()
    private.add_argument("plan", type=Path)
    private.add_argument("ready", type=Path)
    worker = private.parse_args()
    train_worker(worker.plan, worker.ready)
