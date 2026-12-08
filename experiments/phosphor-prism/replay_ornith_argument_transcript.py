"""Replay the argument development prompts downstream of Ornith's audio perception."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from secrets import token_hex
from threading import Event
import time

import httpx

from replay_ornith_tool_horizon import production_episodic_portal
from score_tool_horizon import arguments_match, result_matches
from sophon_harness.ornith import AudioTurn, OrnithBackplane
from sophon_harness.tools import PortalTools
from tool_horizon_portal import horizon_portal
from tool_horizon_recording import file_sha, write_json
from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime
from verify_tool_horizon_provider import materialize


def set_scale(client, path, scale):
    loaded = client.get("/lora-adapters").raise_for_status().json()
    if len(loaded) != 1 or Path(loaded[0]["path"]).resolve() != path.resolve():
        raise ValueError("the isolated server has a different adapter loaded")
    identifier = loaded[0]["id"]
    client.post("/lora-adapters", json=[{"id": identifier, "scale": scale}]).raise_for_status()
    loaded = client.get("/lora-adapters").raise_for_status().json()
    if len(loaded) != 1 or loaded[0]["id"] != identifier or loaded[0]["scale"] != scale:
        raise ValueError("the isolated server did not apply the requested adapter scale")
    return loaded[0]


def exact_effect(expected, proposed, receipts, files, case):
    if files != {name: sha256(value.encode()).hexdigest() for name, value in case["expected_files"].items()}:
        return False
    if not expected:
        return not (proposed or receipts)
    wanted, = expected
    if wanted["tool"] == "workspace_file" and proposed and proposed[0]["tool"] == "tool_search":
        if not receipts:
            return False
        discovery, *receipts = receipts
        if (discovery["arguments"] != {"family": "filesystem"} or discovery["status"] != "ok"
                or not discovery["result"].get("allowlisted_only")
                or "workspace_file" not in discovery["result"].get("available_tools", ())):
            return False
        proposed = proposed[1:]
    if len(proposed) != 1 or len(receipts) != 1:
        return False
    call, = proposed
    receipt, = receipts
    return (wanted["tool"] == call["tool"] == receipt["tool"] and call["arguments"] == receipt["arguments"]
            and arguments_match(wanted, receipt) and result_matches(wanted, receipt))


def replay(args, case, profile, catalog, root, arm, setting):
    directory = root / arm / case["id"]
    workspace = directory / "workspace"
    workspace.mkdir(parents=True, mode=0o700)
    materialize(workspace, case["initial_files"])
    step, = case["turns"]
    token = token_hex(24)
    token_path = directory / "tool.token"
    token_path.write_text(token + "\n")
    token_path.chmod(0o600)
    calls, returned, receipts, diagnostics = [], [], [], []
    reply, error = "", None
    cancelled = Event()
    started = time.monotonic()

    def record_diagnostic(**fields):
        if "calls" in fields:
            fields["calls"] = [call.as_message_call() for call in fields["calls"]]
        diagnostics.append(fields)

    try:
        with (production_episodic_portal(directory, workspace, args.episode_adapters, token) as provider,
              horizon_portal(workspace, catalog, token, receipts.append, episodic_provider=provider) as (url, scope),
              PortalTools(url, token_path, tool_timeout_s=profile["tool_timeout_s"]) as tools,
              OrnithBackplane(args.url, "ornith-1.5-9b") as backplane,
              backplane.interruptible(cancelled, diagnostics=record_diagnostic)):
            messages = [{"role": "system", "content": profile["system_prompt"]}, {"role": "user", "content": ""}]
            runtime = NativeTurnRuntime(backplane, speak_tool_prefaces=profile["speak_tool_prefaces"])
            try:
                for event in tools.run_committed_turn(
                    runtime, messages, media=AudioTurn(b"", user_text=step["prompt"]), cancelled=cancelled,
                    await_commit=lambda: True, speak=False, max_new_tokens=profile["max_new_tokens"],
                    max_tool_rounds=backplane.tool_rounds, language=profile["language"],
                ):
                    if isinstance(event, NativeAssistantTurn):
                        calls.extend({"id": call.id, "tool": call.name, "arguments": call.arguments} for call in event.calls)
                        if not event.calls:
                            reply = event.text
                    elif isinstance(event, NativeToolResult):
                        returned.append({"id": event.call.id, "tool": event.call.name, "status": event.status, "result": event.data})
            except (OSError, RuntimeError, ValueError, httpx.HTTPError) as exc:
                error = f"{type(exc).__name__}: {exc}"
            files = scope.snapshot()
    finally:
        token_path.unlink(missing_ok=True)
    row = {"case": case["id"], "group_id": case["group_id"], "variant": case["variant"], "arm": arm,
           "adapter": setting, "calls": calls, "results_seen_by_model": returned, "provider_receipts": receipts,
           "workspace_sha256": files, "exact_effect": error is None and exact_effect(step["required"], calls, receipts, files, case),
           "reply": reply, "error": error, "diagnostics": diagnostics, "elapsed_s": round(time.monotonic() - started, 3)}
    write_json(directory / "receipt.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "catalog", "profile", "episode-adapters", "adapter", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--url", required=True)
    args = parser.parse_args()
    output = args.out
    cases = [case for case in json.loads(args.cases.read_text()) if case["split"] == "development"]
    counts = {variant: sum(case["variant"] == variant for case in cases) for variant in ("direct", "corrected", "quoted")}
    if len(cases) != 27 or set(counts.values()) != {9}:
        raise ValueError("the transcript control requires the registered 27-turn panel")
    profile, catalog = (json.loads(path.read_text()) for path in (args.profile, args.catalog))
    seed = 73051
    rng = Random(seed)
    rng.shuffle(cases)
    output.mkdir(mode=0o700)
    write_json(output / "run-identity.json", {name: file_sha(getattr(args, name)) for name in ("cases", "catalog", "profile", "adapter")} |
               {"scope": "authored transcript control through the deployed Ornith harness, with no acoustic or speaker score", "seed": seed})
    rows = []
    with (OrnithBackplane(args.url, "ornith-1.5-9b") as backplane, (output / "progress.jsonl").open("x") as progress):
        for index, case in enumerate(cases):
            arms = [("parent", 0.0), ("adapter", 1.0)]
            if index % 2:
                arms.reverse()
            for arm, scale in arms:
                setting = set_scale(backplane.client, args.adapter, scale)
                row = replay(args, case, profile, catalog, output, arm, setting)
                rows.append(row)
                progress.write(json.dumps({field: row[field] for field in ("case", "arm", "exact_effect", "error", "elapsed_s")}) + "\n")
                progress.flush()
        set_scale(backplane.client, args.adapter, 0.0)
    write_json(output / "summary.json", {arm: {
        "attempted": sum(row["arm"] == arm for row in rows),
        "positive_exact_effects": sum(row["arm"] == arm and row["variant"] != "quoted" and row["exact_effect"] for row in rows),
        "quoted_with_tool_call": sum(row["arm"] == arm and row["variant"] == "quoted" and bool(row["calls"]) for row in rows),
    } for arm in ("parent", "adapter")})


if __name__ == "__main__":
    main()
