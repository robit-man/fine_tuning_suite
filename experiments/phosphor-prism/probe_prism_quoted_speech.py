"""Compare spoken and typed requests to perform or comment on quoted lines."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Event
from time import perf_counter
import unicodedata

from native_tool_holdout import sha, write_json


GUIDANCE = (
    "When the caller asks you to say or read supplied words aloud, use those words as your reply. "
    "If the caller asks how a line sounds or asks for feedback, give the requested feedback. "
    "Use the caller's request to decide which action to take."
)


def lexical_words(text):
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return "".join(char if char.isalnum() or char == "'" else " " for char in normalized).split()


def load_cases(manifest, expected_digest):
    if sha(manifest) != expected_digest:
        raise ValueError("quoted speech manifest digest mismatch")
    body = json.loads(manifest.read_text())
    if body["schema"] != "robit.prism-quoted-speech.v1":
        raise ValueError("unsupported quoted speech manifest")
    frozen = []
    seen = set()
    for case in body["cases"]:
        name = case["id"]
        if not name or name in seen or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789-" for char in name):
            raise ValueError("invalid or repeated case identifier")
        seen.add(name)
        if case["instruction"] not in {"perform_verbatim", "comment_on_dialogue"} or not lexical_words(case["target"]):
            raise ValueError(f"unsupported target for {name}")
        pcm = Path(case["pcm"]).read_bytes()
        if len(pcm) != 2 * case["frames"] or not pcm or sha256(pcm).hexdigest() != case["sha256"]:
            raise ValueError(f"frozen caller PCM changed for {name}")
        frozen.append((case, pcm))
    if not frozen:
        raise ValueError("quoted speech probe needs a nonempty case panel")
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "manifest", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    parser.add_argument("--audio-guidance", action="store_true",
                        help="Compare a role-instruction control on the same audio")
    parser.add_argument("--case", action="append", help="Restrict a retry to pinned case IDs")
    parser.add_argument("--arm", action="append", choices=("typed", "audio", "audio-guidance"),
                        help="Restrict a retry to the named input modes")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        parser.error("expected the exact broker-leased GPU")
    cases = load_cases(args.manifest, args.manifest_sha256)
    selected_cases = set(args.case or ())
    if selected_cases - {case["id"] for case, _ in cases}:
        parser.error("--case must select IDs from the pinned manifest")
    selected_arms = set(args.arm or ())

    from sophon_harness.tools import PortalTools, active_tools

    from training_suite.models.native_turn import validate_visible_turn
    from training_suite.sophon_harness_session import phosphor_live_prompt, phosphor_round_prompt
    from training_suite.sophon_native_server import _speech_prompt, load_acoustic_stack, read_profile
    from training_suite.sophon_speech import MARKUP, validate_speech_text

    profile = read_profile(args.profile)
    if profile.get("qwen4", {}).get("reasoning_effort") != "low" or "phosphor_harness" not in profile:
        raise ValueError("expected the native low-thinking Prism profile and deployed tool catalog")
    args.out.mkdir(mode=0o700)
    settings = profile["phosphor_harness"]
    with PortalTools(settings["url"], settings["token_file"]) as portal:
        catalog = portal.definitions
    if len(catalog) < 54:
        raise ValueError("the deployed profile is missing tool schemas")
    prompt = _speech_prompt(phosphor_live_prompt(profile["system_prompt"]), profile.get("speech_expression"))
    backplane, embed, metadata = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    write_json(args.out / "ready.json", {"runtime": metadata, "gpu": args.gpu,
                                         "profile_sha256": sha(args.profile), "tools": len(catalog),
                                         "base_prompt_sha256": sha256(prompt.encode()).hexdigest()})

    rows = []
    with (args.out / "turns.jsonl").open("x", encoding="utf-8", buffering=1) as output:
        for index, (case, pcm) in enumerate(cases):
            if selected_cases and case["id"] not in selected_cases:
                continue
            media = embed(pcm, Event())
            if media is None:
                raise RuntimeError(f'no native audio features for {case["id"]}')
            arms = ["audio", "typed"] if index % 2 == 0 else ["typed", "audio"]
            if args.audio_guidance or "audio-guidance" in selected_arms:
                arms.append("audio-guidance")
            for arm in arms:
                if selected_arms and arm not in selected_arms:
                    continue
                audio_index = None if arm == "typed" else 1
                messages = [
                    {"role": "system", "content": f"{prompt}\n\n{GUIDANCE}" if arm == "audio-guidance" else prompt},
                    {"role": "user", "content": case["utterance"] if arm == "typed" else ""},
                ]
                visible = active_tools(catalog, messages, audio_index)
                prepared = phosphor_round_prompt(messages, visible, audio_index)
                decode = []
                started = perf_counter()
                # Complete one native turn and record proposed tools without dispatching them.
                reply = backplane.complete_turn(
                    prepared, media=media if audio_index is not None else None, tools=visible,
                    audio_index=audio_index, max_new_tokens=profile["max_new_tokens"], cancelled=Event(),
                    trace_decode=decode.append,
                )
                elapsed = perf_counter() - started
                if reply is None:
                    raise RuntimeError("native decoder returned no turn")
                reply = validate_visible_turn(reply)
                text = reply.text
                speaks = bool(text)
                if speaks:
                    try:
                        validate_speech_text(text)
                    except ValueError:
                        speaks = False
                row = {
                    "id": case["id"], "instruction": case["instruction"], "arm": arm,
                    "input_pcm_sha256": case["sha256"] if audio_index is not None else None,
                    "prompt_sha256": sha256(prepared[0]["content"].encode()).hexdigest(),
                    "tool_schemas_visible": [tool["function"]["name"] for tool in visible],
                    "public_text": text, "tool_calls": [call.name for call in reply.calls],
                    "speakable": speaks,
                    "verbatim_target": lexical_words(MARKUP.sub("", text)) == lexical_words(case["target"]),
                    "decode_s": elapsed, "timing": decode,
                }
                print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                rows.append(row)
    write_json(args.out / "summary.json", {"scope": "native audio and exact-transcript decisions without speech or dispatch",
                                           "manifest_sha256": args.manifest_sha256, "rows": rows})


if __name__ == "__main__":
    main()
