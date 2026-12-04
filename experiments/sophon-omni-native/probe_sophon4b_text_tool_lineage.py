"""Compare stock and unmerged Sophon 4B native text-tool behavior on CPU."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config

from training_suite.models.native_turn import decode_native_turn


CASES = [
    ("get_weather", "Read a city's current weather.", {"city": "Seattle"},
     "What is the weather in Seattle right now?"),
    ("sum_numbers", "Return the sum of two integers.", {"left": 17, "right": 29},
     "Please use the sum_numbers tool to add seventeen and twenty-nine."),
]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evaluate(root: Path, config: Qwen3Config, tokenizer, max_new_tokens: int) -> list[dict]:
    mapping = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "language_model."
    weights = {name.removeprefix(prefix): (name, shard) for name, shard in mapping.items() if name.startswith(prefix)}
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
    with ExitStack() as stack:
        files = {name: stack.enter_context(safe_open(root / name, framework="pt", device="cpu")) for name in {p for _, p in weights.values()}}
        state = {key: files[shard].get_tensor(name) for key, (name, shard) in weights.items()}
        if config.tie_word_embeddings and "lm_head.weight" not in state:
            state["lm_head.weight"] = state["model.embed_tokens.weight"]
        model.load_state_dict(state, strict=True, assign=True)
        model.tie_weights()
        model.eval()
        if any(p.device.type != "cpu" or p.dtype != torch.bfloat16 for p in model.parameters()):
            raise RuntimeError("text control must use the original BF16 state on CPU")
        rows = []
        with torch.inference_mode():
            for name, description, args, question in CASES:
                tool = {"type": "function", "function": {"name": name, "description": description, "parameters": {
                    "type": "object", "required": list(args), "additionalProperties": False,
                    "properties": {key: {"type": "integer" if isinstance(value, int) else "string"} for key, value in args.items()},
                }}}
                messages = [
                    {"role": "system", "content": "Use the supplied tool when the user asks. Return its structured call."},
                    {"role": "user", "content": question},
                ]
                inputs = tokenizer.apply_chat_template(
                    messages, tools=[tool], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                )
                ids = model.generate(
                    **inputs, do_sample=False, max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.eos_token_id, use_cache=True,
                )[0, inputs["input_ids"].shape[1]:]
                text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                parse_error = None
                try:
                    calls = decode_native_turn("qwen3", text).calls
                except ValueError as error:
                    calls = ()
                    parse_error = str(error)
                rows.append({
                    "question": question, "tool": tool, "expected_arguments": args,
                    "input_tokens": inputs["input_ids"].shape[1], "generated_tokens": ids.numel(),
                    "decoded_native_output": text, "parse_error": parse_error,
                    "passed": len(calls) == 1 and calls[0].name == name and calls[0].arguments == args,
                })
    del state, model
    gc.collect()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "unmerged", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cpu-threads", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()
    if args.out.exists() or not 0 < args.cpu_threads <= 8 or not 0 < args.max_new_tokens <= 256:
        parser.error("choose an unused output and a bounded CPU probe")
    torch.set_num_threads(args.cpu_threads)
    stock_config = args.stock / "config.json"
    if digest(stock_config) != digest(args.unmerged / "config.json"):
        raise ValueError("stock and unmerged text controls must share the original runtime config")
    text_config = json.loads(stock_config.read_text())["text_config"]
    config = Qwen3Config(**text_config)
    tokenizer = AutoTokenizer.from_pretrained(args.stock, local_files_only=True)
    result = {
        "mode": "offline_explicit_cpu_native_text_only", "torch": torch.__version__,
        "cpu_threads": args.cpu_threads, "max_new_tokens": args.max_new_tokens,
        "text_runtime_config_sha256": digest(stock_config), "tokenizer_sha256": digest(args.stock / "tokenizer.json"),
        "stock_index_sha256": digest(args.stock / "model.safetensors.index.json"),
        "unmerged_index_sha256": digest(args.unmerged / "model.safetensors.index.json"),
        "stock": evaluate(args.stock, config, tokenizer, args.max_new_tokens),
        "unmerged": evaluate(args.unmerged, config, tokenizer, args.max_new_tokens),
    }
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: [row["passed"] for row in result[key]] for key in ("stock", "unmerged")}))


if __name__ == "__main__":
    main()
