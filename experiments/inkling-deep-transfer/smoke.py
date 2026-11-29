"""Check real zero-LoRA parity before accepting the native trial environment."""

import json
from pathlib import Path
import sys

BENCH = Path(__file__).resolve().parents[1] / "inkling-evidence-state"
sys.path.insert(0, str(BENCH))
from inference import Chat  # noqa: E402


def main():
    stock_url, candidate_url, model, output = sys.argv[1:]
    stock = Chat("robit/inkling-2-mini:iq3-xs", stock_url, 192, "low", 110)
    zero = Chat("robit/inkling-2-mini:deep-zero", candidate_url, 192, "low", 110)
    adapted = Chat(model, candidate_url, 192, "low", 110)
    if stock.version() != zero.version():
        raise ValueError("stock and candidate must use the same XR runtime version")
    prompts = [
        "Write a Python function sum_debits(values) that returns the sum of negative integers in values.",
        "Write an ansible-free shell command to list regular '.txt' files in the current directory. Keep it concise.",
    ]
    results = []
    for prompt in prompts:
        b = stock.ask(prompt)
        z = zero.ask(prompt)
        if b["error"] or z["error"] or not b["content"] or b["content"] != z["content"]:
            raise RuntimeError(f"zero-LoRA output parity failed: {b['error']!r} {z['error']!r}")
        results.append({"prompt": prompt, "baseline": b, "zero": z})
    record = adapted.ask(prompts[0])
    if record["error"] or not record["content"]:
        raise RuntimeError(f"trained IQ3_XS adapter completion failed: {record['error']!r}")
    with Path(output).open("x") as file:
        print(json.dumps({"stock": stock.digest(), "zero": zero.digest(), "adapted": adapted.digest(),
                          "comparison": results, "adapted_first_response": record}, indent=2), file=file)


if __name__ == "__main__":
    main()
