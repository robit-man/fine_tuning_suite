"""Verify native Qwen4 token-ID rows in GGUF independently of text segmentation."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

import gguf
from gguf.vocab import bytes_to_unicode

from stage_qwen4_ollama import META, VARIANT_REVISION, sha256


def expected_rows(source: Path) -> tuple[dict[int, str], dict[int, str]]:
    tiktoken_path = source / "tiktoken.model"
    config_path = source / "tokenizer_config.json"
    for path in (tiktoken_path, config_path):
        if sha256(path) != META[path.name]:
            raise ValueError(f"the native {path.name} failed its exact variant pin")
    by_byte = bytes_to_unicode()
    normal = {}
    for row in tiktoken_path.read_bytes().splitlines():
        encoded, index = row.split()
        normal[int(index)] = "".join(by_byte[byte] for byte in base64.b64decode(encoded, validate=True))
    if sorted(normal) != list(range(248044)):
        raise ValueError("the pinned tiktoken file did not supply contiguous normal token ranks")
    added = json.loads(config_path.read_text(encoding="utf-8"))["added_tokens_decoder"]
    special = {int(index): item["content"] for index, item in added.items()}
    return normal, special


def fingerprint(rows: list[str]) -> str:
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def audit(source: Path, model: Path, prepared: Path) -> dict:
    normal, special = expected_rows(source)
    gguf_reader = gguf.GGUFReader(str(model), "r")
    architecture = gguf_reader.fields["general.architecture"].contents()
    pretokenizer = gguf_reader.fields["tokenizer.ggml.pre"].contents()
    if architecture != "qwen4exp" or pretokenizer != "qwen4":
        raise ValueError("the GGUF does not carry the native Qwen4 runtime/tokenizer identity")
    actual = gguf_reader.fields["tokenizer.ggml.tokens"].contents()
    normal_mismatches = [index for index, spelling in normal.items() if actual[index] != spelling]
    special_mismatches = [index for index, spelling in special.items() if actual[index] != spelling]

    prepared_config = json.loads((prepared / "tokens.json").read_text(encoding="utf-8"))
    marker = prepared_config["audio_marker"]
    if prepared_config["source_revision"] != VARIANT_REVISION or marker != 248076:
        raise ValueError("unexpected source pin or marker in the prepared acoustic control")
    vectors = {}
    expected = {**normal, **special}
    for name, key in (("text", "text_prompt_tokens"), ("audio", "audio_prompt_tokens_before_expansion")):
        file = prepared / f"{name}-tokens.txt"
        file_sha = sha256(file)
        ids = [int(value) for value in file.read_text(encoding="ascii").split()]
        if file_sha != prepared_config[f"{name}_tokens_sha256"] or len(ids) != prepared_config[key]:
            raise ValueError(f"prepared {name} token vector differs from its receipt")
        if name == "audio" and (ids.count(marker) != 1 or ids[prepared_config["audio_marker_index"]] != marker):
            raise ValueError("prepared audio marker is missing or out of position")
        failures = [
            {"position": pos, "id": index}
            for pos, index in enumerate(ids)
            if index not in expected or index >= len(actual) or actual[index] != expected[index]
        ]
        vectors[name] = {"tokens": len(ids), "source_sha256": file_sha, "mismatches": failures}

    return {
        "schema": "robit.qwen4-gguf-token-id-row-audit.v1",
        "source_revision": VARIANT_REVISION, "tiktoken_file_sha256": META["tiktoken.model"],
        "gguf": str(model), "gguf_architecture": architecture, "gguf_pretokenizer": pretokenizer,
        "gguf_token_rows": len(actual), "gguf_token_row_sha256": fingerprint(actual),
        "normal_rows": len(normal), "normal_row_mismatches": len(normal_mismatches),
        "first_normal_mismatch_ids": normal_mismatches[:32],
        "special_rows": len(special), "special_row_mismatch_ids": special_mismatches,
        "audio_marker": {"id": marker, "native": special[marker], "gguf": actual[marker],
                         "match": actual[marker] == special[marker]},
        "prepared_vectors": vectors,
        "prepared_vectors_receipt_sha256": sha256(prepared / "tokens.json"),
        "segmentation_tested": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "model", "prepared", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.source, args.model, args.prepared)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if result["normal_row_mismatches"] or result["special_row_mismatch_ids"] or any(
        vector["mismatches"] for vector in result["prepared_vectors"].values()
    ):
        raise SystemExit("native Qwen4 token-ID rows differ from the GGUF; see the receipt")


if __name__ == "__main__":
    main()
