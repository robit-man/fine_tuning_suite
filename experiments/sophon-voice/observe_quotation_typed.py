"""Observe the typed lanes and whole-run timing of a frozen quotation evaluation."""

import argparse
import hashlib
import json
from math import ceil, isfinite
from pathlib import Path
import subprocess
import time

from training_suite.observatory import client


def rows(path):
    try:
        data = path.read_text()
    except FileNotFoundError:
        return []
    return [json.loads(line) for line in data.splitlines(keepends=True) if line.endswith("\n")]


def typed_baseline(args, arms):
    receipt = getattr(args, "timing_receipt", None)
    if receipt is None:
        return dict.fromkeys(arms, 60 * args.typical_typed_minutes)
    path, expected_digest = receipt
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_digest:
        raise ValueError("The typed timing receipt does not match its registered digest")
    baseline = json.loads(data)
    seconds = baseline["typed_seconds_by_arm"]
    if (baseline["typed_cases_per_arm"] != args.cases_per_arm or seconds.keys() != set(arms)
            or any(type(value) not in (int, float) or not isfinite(value) or value <= 0 for value in seconds.values())):
        raise ValueError("The typed timing receipt must cover the registered case count and both lanes")
    return seconds


def observe(args):
    args.run = args.run.resolve()
    evaluation = args.run / "evaluation"
    acoustic_path = evaluation / "expression-attempts.jsonl"
    files = {arm: evaluation / f"typed-{arm}.jsonl" for arm in ("frozen", "adapted")}
    typed_seconds = typed_baseline(args, files)
    stage = args.stage
    curriculum = "phosphor-voice"
    sent = {}
    while True:
        active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", args.unit]).returncode == 0
        acoustic = rows(acoustic_path)
        forecast = []
        typed_running = []
        typed_measured = typed_planned = 0.
        for arm, path in files.items():
            observed = rows(path)
            done = len({row["id"] for row in observed})
            if (done != len(observed) or done > args.cases_per_arm
                    or any(type(row.get("passed")) is not bool for row in observed)):
                raise ValueError(f"Typed {arm} receipt does not match the registered case count")
            passed = sum(row["passed"] for row in observed)
            status = "done" if done == args.cases_per_arm else (
                "failed" if not active else "running" if path.exists() else "waiting")
            workflow = f"{args.owner}-typed-{arm}"
            resources = [f"path:{path}"]
            if status == "running":
                resources += [f"gpu:{args.gpu}", f"lease:{args.owner}"]
                typed_running.append(arm)
            fields = {"title": f"Native typed tool holdout · {arm}", "kind": "eval", "curriculum": curriculum,
                      "stage": stage, "status": status, "done": done, "passed": passed, "failed": done - passed,
                      "total": args.cases_per_arm, "unit": "typed cases", "resources": resources}
            now = time.monotonic()
            previous, sent_at = sent.get(workflow, ({}, 0.))
            if fields != previous or now - sent_at >= 60:
                fields["log"] = f"{done} of {args.cases_per_arm} typed holdout cases scored on the {arm} runtime."
                if "error" not in client.report(workflow, **fields):
                    sent[workflow] = ({key: value for key, value in fields.items() if key != "log"}, now)
            forecast.append(f"{done}/{args.cases_per_arm} {arm} typed")
            left = args.cases_per_arm - done
            acoustic_result = evaluation / f"{arm}.json"
            if status == "running" and done >= 2 and acoustic_result.is_file():
                elapsed = max(0., path.stat().st_mtime - acoustic_result.stat().st_mtime)
                typed_measured += elapsed * left / done
            else:
                typed_planned += typed_seconds[arm] * left / args.cases_per_arm

        if not active:
            break
        if acoustic and not (evaluation / "summary.json").exists():
            if typed_running:
                lane = ", ".join(typed_running)
                client.report(args.owner, status="running", done=len(acoustic), total=args.acoustic_cases,
                              log=f"The {lane} typed holdout is running between the acoustic comparisons.")
            # Exclude the completed frozen typed lane from the measured acoustic rate.
            began = (evaluation / "ready.json").stat().st_mtime
            elapsed = acoustic_path.stat().st_mtime - began
            if any(row["arm"] == "adapted" for row in acoustic):
                typed_began = (evaluation / "frozen.json").stat().st_mtime
                typed_finished = files["frozen"].stat().st_mtime
                elapsed -= max(0., typed_finished - typed_began)
            acoustic_left = max(0, args.acoustic_cases - len(acoustic))
            acoustic_seconds = max(0., elapsed) * acoustic_left / len(acoustic)
            baseline = getattr(args, "typed_baseline", "the prior matched evaluation's pace")
            measured_seconds = acoustic_seconds + typed_measured
            minutes = max(1, ceil((measured_seconds + typed_planned) / 60))
            note = (f"{len(acoustic)}/{args.acoustic_cases} acoustic, {', '.join(forecast)}. "
                    f"Estimate includes about {ceil(acoustic_seconds / 60)} min of acoustic generation "
                    f"and {ceil(typed_measured / 60)} min of typed checks at this run's pace, "
                    f"plus {ceil(typed_planned / 60)} min of typed checks based on {baseline}.")
            client.call("/api/stage", {"curriculum": curriculum, "stage": stage,
                                       "remaining_minutes": minutes, "remaining_workflow": args.owner,
                                       "measured_remaining_seconds": measured_seconds, "note": note})
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--stage", default="delivery-native-quoted-role-context-evaluation")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--acoustic-cases", type=int, default=138)
    parser.add_argument("--cases-per-arm", type=int, default=24)
    baseline = parser.add_mutually_exclusive_group(required=True)
    baseline.add_argument("--typical-typed-minutes", type=float)
    baseline.add_argument("--timing-receipt", nargs=2, metavar=("PATH", "SHA256"),
                          help="Use pinned per-lane estimates from a completed comparison")
    parser.add_argument("--typed-baseline", default="the prior matched evaluation's pace",
                        help="Describe the measured lane used for the typed estimate")
    observe(parser.parse_args())
