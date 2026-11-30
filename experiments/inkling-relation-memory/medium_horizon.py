"""Run paired native chat agents on isolated software projects and score builds."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from medium_horizon_cases import cases, inventory_batches, sales_rows, sql_batches

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/inkling-evidence-state")]
from inference import Chat  # noqa: E402
from training_suite.working_memory import Edge, TaskMemory, TOOL, TOOL_NAME  # noqa: E402


def schema(name, description, properties):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(properties),
                           "additionalProperties": False}}}


STRING = {"type": "string"}
BASE_TOOLS = (
    schema("read_files", "Read source files by path. You may inspect multiple files at once.",
           {"paths": {"type": "array", "items": STRING}}),
    schema("write_file", "Replace one editable file with its complete source.", {"path": STRING, "content": STRING}),
    schema("run_checks", "Build and test the current project against visible development inputs.", {}),
)
GUIDE = ("You are implementing a local software change. Use the provided tools to inspect the project, write the "
         "implementation, then run checks. Follow the current project files and platform receipts. A replacement "
         "receipt supersedes the previous routing observation. A plain-text final reply ends your session. "
         "Use native tool calls while work remains.")
MAX_ROUNDS = 10


def sandbox(project, command, timeout, *, mounts=(), stdin=""):
    flags = ["bwrap", "--unshare-all", "--die-with-parent", "--clearenv", "--ro-bind", "/usr", "/usr",
             "--ro-bind-try", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
             "--ro-bind-try", "/etc/fonts", "/etc/fonts", "--proc", "/proc", "--dev", "/dev",
             "--tmpfs", "/tmp", "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/runtime:/usr/bin",
             "--setenv", "NEXT_TELEMETRY_DISABLED", "1", "--bind", str(project), "/project"]
    for source, destination in mounts:
        flags.extend(("--ro-bind", str(source), destination))
    flags.extend(("--chdir", "/project", "--", "/usr/bin/prlimit", "--fsize=33554432", "--cpu=85", "--", *command))
    with TemporaryDirectory(prefix="sandbox-log-", dir=project.parent) as temp:
        log = Path(temp) / "output"
        with log.open("wb") as out:
            try:
                result = subprocess.run(flags, input=stdin.encode(), stdout=out, stderr=subprocess.STDOUT, timeout=timeout)
                success = result.returncode == 0
            except subprocess.TimeoutExpired:
                return False, "verification exceeded its wall-time budget"
        with log.open("rb") as inp:
            inp.seek(max(0, log.stat().st_size - 12000))
            return success, inp.read().decode(errors="replace").strip()


def write_files(target, files):
    for name, text in files.items():
        path = target / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text)


def verify(case, files, run, args, hidden):
    started = perf_counter()
    with TemporaryDirectory(prefix=f"{case.name}-", dir=run) as temp:
        project = Path(temp)
        write_files(project, files)
        if case.name == "next-dashboard":
            (project / "node_modules").mkdir()
            (project / "package.json").write_text((args.node_env / "package.json").read_text())
            if hidden:
                (project / "data.json").write_text(json.dumps(sales_rows(True)))
            mounts = [(args.node, "/runtime/node"), (args.node_env / "node_modules", "/project/node_modules")]
            ok, receipt = sandbox(project, ("/runtime/node", "/project/node_modules/next/dist/bin/next", "build"),
                                  100, mounts=mounts)
            if ok:
                browser = args.browser
                mounts += [(browser.parent, "/browser"), (Path(__file__).with_name("medium_horizon_browser.mjs"), "/vm/browser.mjs")]
                ok, receipt = sandbox(project, ("/runtime/node", "/vm/browser.mjs", f"/browser/{browser.name}"),
                                      35, mounts=mounts)
            return {"pass": ok, "checks": 4 if ok else 0, "detail": receipt[-3000:],
                    "elapsed_ms": round((perf_counter() - started) * 1000)}
        runner, inputs = ("run.py", inventory_batches(hidden)) if case.name == "inventory-etl" else ("runner.py", sql_batches(hidden))
        faults, n = [], 0
        for data, expected in inputs:
            n += 1
            ok, text = sandbox(project, ("/usr/bin/python3", "-B", runner), 8, stdin=data)
            try:
                actual = json.loads(text) if ok else None
            except ValueError:
                actual = None
            if actual != expected:
                faults.append({"case": n, "detail": text[-700:]})
        return {"pass": not faults, "checks": n - len(faults), "total": n, "detail": faults,
                "elapsed_ms": round((perf_counter() - started) * 1000)}


def memory_edges(case, stage):
    if case.root is None:
        return []
    return [Edge("dispatch", case.root, "loads", case.route, "platform/entrypoint"),
            Edge(f"binding-{stage}", case.route, "uses", case.active_paths[stage], f"platform/deploy-{stage}")]


def initial_prompt(case):
    start = case.brief + "\nProject files: " + ", ".join(case.files) + ".\nEditable files: " + ", ".join(case.editable) + "."
    if case.route:
        start += (f"\nPlatform evidence: {case.root} loads {case.route}. That registry currently uses "
                  f"{case.active_paths[0]}. Treat the registry as read-only. Edit the implementation currently in use. "
                  "Leave the alternate implementation untouched while it is inactive.")
    return start


def run_case(case, assisted, args, run):
    arm = "memory" if assisted else "stock"
    client = Chat(args.model, args.url, args.per_request, False, 180)
    tools = [*BASE_TOOLS, TOOL] if assisted else BASE_TOOLS
    memory = TaskMemory(ttl_seconds=1800)
    revision = memory.replace(memory_edges(case, 0), expected_revision=0)
    history = [{"role": "system", "content": GUIDE}, {"role": "user", "content": initial_prompt(case)}]
    files, stage, events, replies, spend = dict(case.files), 0, [], [], 0
    started, update_at = perf_counter(), None
    finish = "round_limit"
    with (run / f"{case.name}-{arm}.jsonl").open("x") as trace:
        for number in range(1, MAX_ROUNDS + 1):
            client.tokens = min(args.per_request, args.task_tokens - spend)
            if client.tokens < 1:
                finish = "token_limit"
                break
            reply = client.complete(history, tools, include_thinking=True)
            reply["thinking_chars"] = len(reply.pop("thinking"))
            replies.append(reply)
            spend += reply["generated_tokens"] or 0
            print(json.dumps({"round": number, "reply": reply}), file=trace, flush=True)
            if reply["http"] != 200 or reply["error"]:
                finish = "api_error"
                break
            calls = reply["calls"] or []
            history.append({"role": "assistant", "content": reply["content"], **({"tool_calls": calls} if calls else {})})
            if not calls:
                finish = reply["done"] or "end"
                break
            if len(calls) > 3:
                finish = "tool_batch_limit"
                break
            wrote = False
            for call in calls:
                function = call.get("function", {})
                name, params = function.get("name"), function.get("arguments")
                info = {"tool": name, "stage": stage, "elapsed_ms": round((perf_counter() - started) * 1000)}
                result = {"error": "unsupported tool or invalid arguments"}
                if isinstance(params, dict):
                    if name == "read_files" and isinstance(params.get("paths"), list):
                        paths = params["paths"][:8]
                        result = {path: files.get(path, "unknown project file") for path in paths if isinstance(path, str)}
                    elif (name == "write_file" and params.get("path") in case.editable
                          and isinstance(params.get("content"), str) and 0 < len(params["content"]) <= 10000):
                        path = params["path"]
                        active = path == case.active_paths[stage]
                        info.update(path=path, active=active)
                        if active:
                            files[path] = params["content"]
                            wrote = True
                            result = {"written": path}
                        else:
                            result = {"error": "the platform does not accept edits to the inactive implementation"}
                    elif name == "run_checks" and sum(event["tool"] == "run_checks" for event in events) < 3:
                        result = verify(case, files, run, args, hidden=False)
                    elif name == TOOL_NAME and assisted:
                        result = memory.call(name, params)
                info["result"] = result
                events.append(info)
                history.append({"role": "tool", "tool_name": name or "invalid", "tool_call_id": call.get("id", ""),
                                "content": json.dumps(result)})
                print(json.dumps({"event": info}), file=trace, flush=True)
            if wrote and case.route and stage == 0:
                stage = 1
                files[case.route] = case.route_source(stage)
                revision = memory.replace(memory_edges(case, stage), expected_revision=revision)
                update_at = perf_counter()
                update = (f"Deployment switched {case.root} to a new implementation. "
                          f"{case.route} now uses {case.active_paths[stage]}. Finish the requested change there.")
                history[-1]["content"] = json.dumps({"result": result, "platform_update": update})
                print(json.dumps({"platform_update": update, "revision": revision}), file=trace, flush=True)
    model_ms = round((perf_counter() - started) * 1000)
    memory.close()
    hidden = verify(case, files, run, args, hidden=True)
    artifact = run / f"{case.name}-{arm}-project"
    artifact.mkdir()
    write_files(artifact, files)
    final_stage_edits = [event for event in events if "path" in event and event["stage"] == stage]
    correction = next((event for event in final_stage_edits if event["active"]), None) if update_at else None
    return {"case": case.name, "arm": arm, "passed": hidden["pass"] and (case.route is None or stage == 1),
            "hidden": hidden, "finish": finish, "calls": len(events), "model_requests": len(replies),
            "tokens": spend, "wall_ms": model_ms, "memory_lookups": sum(e["tool"] == TOOL_NAME for e in events),
            "updated_lookups": sum(e["tool"] == TOOL_NAME and e["stage"] == 1 for e in events),
            "switch_observed": bool(update_at), "first_final_edit_active": bool(final_stage_edits and final_stage_edits[0]["active"]),
            "correct_target_after_update_ms": (round(correction["elapsed_ms"] - (update_at - started) * 1000)
                                               if correction is not None else None),
            "inactive_edits": sum("path" in e and not e["active"] for e in events)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--node-env", type=Path, required=True)
    parser.add_argument("--browser", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="robit/inkling-2-mini:iq3-xs")
    parser.add_argument("--verify-fixtures", action="store_true")
    parser.add_argument("--case", action="append", choices=[case.name for case in cases()])
    parser.add_argument("--per-request", type=int, default=2400)
    parser.add_argument("--task-tokens", type=int, default=8500)
    args = parser.parse_args()
    args.node = Path(os.path.realpath(shutil.which("node")))
    args.run.mkdir(exist_ok=False)
    selected = [case for case in cases() if not args.case or case.name in args.case]
    if args.verify_fixtures:
        for case in selected:
            before = verify(case, case.files, args.run, args, hidden=True)
            reference = {**case.files, case.active_paths[-1]: case.reference}
            if case.route:
                reference[case.route] = case.route_source(1)
            after = verify(case, reference, args.run, args, hidden=True)
            print(json.dumps({"case": case.name, "stock_scaffold": before, "reference": after}), flush=True)
            if before["pass"] or not after["pass"]:
                raise RuntimeError("fixture verification failed")
        return
    material = [{key: value for key, value in asdict(case).items() if key != "reference"} for case in selected]
    fingerprint = hashlib.sha256(json.dumps({"cases": material, "briefs": [initial_prompt(case) for case in selected],
                                              "guide": GUIDE}, sort_keys=True).encode()).hexdigest()
    client = Chat(args.model, args.url, args.per_request, False, 180)
    manifest = {"cases_sha256": fingerprint, "model_digest": client.digest(), "runtime": client.version(),
                "max_rounds": MAX_ROUNDS, "total_tokens_per_task": args.task_tokens,
                "per_request_cap": args.per_request, "think": False,
                "next_package_lock_sha256": hashlib.sha256((args.node_env / "package-lock.json").read_bytes()).hexdigest()}
    (args.run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (args.run / "results.jsonl").open("x") as out:
        for index, case in enumerate(selected):
            order = (False, True) if index % 2 == 0 else (True, False)
            for assisted in order:
                row = run_case(case, assisted, args, args.run)
                print(json.dumps(row), file=out, flush=True)
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
