"""Track the independent word clocks and sequential voice banks in a native comparison."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import monotonic, sleep
import json
import re
import subprocess

from training_suite.observatory.client import call, report


CLOCKS = {
    "ctc": ("native-ctc.log", "native-ctc/summary.json", re.compile(rb"^(\d+)/(\d+) ")),
    "whisper": ("native-whisper.log", "native-whisper-score.json", re.compile(rb"^Whisper recordings (\d+)/(\d+)$")),
}


def progress(bank, clock, takes, *, fresh_only=False):
    log, result, pattern = CLOCKS[clock]
    if fresh_only:
        log, result = f"new-{log}", f"new-{result}"
    try:
        receipt = json.loads((bank / result).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        receipt = None
    if receipt is not None:
        rows = receipt["rows"]
        if len(rows) != takes:
            raise ValueError(f"Incomplete {clock} receipt in {bank}")
        return takes, "done"
    if not (bank / log).is_file():
        return 0, "waiting"
    reports = (pattern.match(line) for line in (bank / log).read_bytes().splitlines())
    counts = [(int(match[1]), int(match[2])) for match in reports if match]
    if counts and (counts[-1][1] != takes or counts[-1][0] > takes):
        raise ValueError(f"Changed {clock} progress total in {bank}")
    return counts[-1][0] if counts else 0, "running"


def reference_times(banks, takes):
    durations = {clock: [] for clock in (*CLOCKS, "seal")}
    for bank in banks:
        release = (bank / "broker-after.json").stat().st_mtime
        clock_ends = []
        for clock, (_, name, _) in CLOCKS.items():
            path = bank / name
            receipt = json.loads(path.read_text())
            if len(receipt["rows"]) != takes or receipt["device"] != "cpu":
                raise ValueError(f"Time reference is a different {clock} workload in {bank}")
            duration = path.stat().st_mtime - release
            if duration <= 0:
                raise ValueError(f"Missing CPU release-to-receipt duration in {bank}")
            durations[clock].append(duration)
            clock_ends.append(path.stat().st_mtime)
        sealed = (bank / "pilot-decision.json").stat().st_mtime
        if sealed <= max(clock_ends):
            raise ValueError(f"Missing terminal acoustic scoring duration in {bank}")
        durations["seal"].append(sealed - max(clock_ends))
    return {key: median(values) for key, values in durations.items()}


def clock_eta(samples, done, total, reference):
    if len(samples) >= 4:
        elapsed = samples[-1][0] - samples[0][0]
        delta = samples[-1][1] - samples[0][1]
        if elapsed >= 45 and delta >= 8:
            return (total - done) * elapsed / delta, True
    return (total - done) * reference / total, False


def observe(args):
    reference_takes = args.reference_takes or args.takes
    prior = reference_times(args.reference, reference_takes)
    for clock in CLOCKS:
        prior[clock] *= args.takes / reference_takes
    history = {(bank, clock): [] for bank in args.bank for clock in CLOCKS}
    seal_since = {}
    with args.journal.open("a") as journal:
        while True:
            state = subprocess.run(["systemctl", "--user", "show", args.unit, "-p", "ActiveState", "--value"],
                                   capture_output=True, text=True, check=True, timeout=5).stdout.strip()
            if state in ("failed", "inactive"):
                for name, clock in history:
                    done, status = progress(args.run / name, clock, args.takes, fresh_only=args.fresh_only)
                    final = {"done": "done", "waiting": "skipped", "running": "failed"}[status]
                    report(f"{args.workflow}-{name}-{clock}", status=final, done=done, total=args.takes,
                           resources=[f"path:{args.run / name}"])
                return
            live = call("/api/state").get("workflows", {}).get(args.workflow, {})
            if live.get("status") != "running" or live.get("unit") != "recognitions":
                sleep(15)
                continue
            now = monotonic()
            records, measured, forecast = {}, 0., 0.
            for name in args.bank:
                bank = args.run / name
                values, completion, clocks = [], [], {}
                for clock in CLOCKS:
                    done, status = progress(bank, clock, args.takes, fresh_only=args.fresh_only)
                    samples = history[name, clock]
                    if done and (not samples or done > samples[-1][1]):
                        samples.append((now, done))
                    clock_id = f"{args.workflow}-{name}-{clock}"
                    report(clock_id, title=f"{name.capitalize()} voice {clock.upper()} words", status=status,
                           curriculum=args.curriculum, stage=args.stage, kind="eval",
                           done=done, total=args.takes, unit="recordings",
                           resources=["cpu", f"path:{bank}"] if status == "running" else [f"path:{bank}"])
                    completion.append(status == "done")
                    eta, timed = (0., True) if status == "done" else clock_eta(samples, done, args.takes, prior[clock])
                    clocks[clock] = {"done": done, "status": status, "seconds": round(eta), "live": timed}
                    values.append((eta, timed))
                # Clocks within a voice overlap. The supervisor processes the voices in sequence.
                longest, timed = max(values, key=lambda value: value[0])
                if timed:
                    measured += longest
                else:
                    forecast += longest
                if not (bank / "pilot-decision.json").is_file():
                    seal_elapsed = now - seal_since.setdefault(name, now) if all(completion) else 0.
                    forecast += max(5., prior["seal"] - seal_elapsed)
                records[name] = clocks
            if measured + forecast:
                names = " / ".join(f"{voice} Whisper {row['whisper']['done']}/{args.takes}"
                                   for voice, row in records.items())
                note = (f"{names}. Concurrent clocks are timed separately. Later voice scoring and receipt sealing "
                        "use comparable completed CPU runs until live progress is available.")
                total_seconds = round(measured + forecast)
                call("/api/stage", {"curriculum": args.curriculum, "stage": args.stage,
                                    "remaining_workflow": args.workflow, "note": note,
                                    "remaining_minutes": max(1., total_seconds / 60),
                                    "measured_remaining_seconds": round(measured)})
                journal.write(json.dumps({"observed_utc": datetime.now(timezone.utc).isoformat(),
                                          "live_seconds": round(measured), "planned_seconds": round(forecast),
                                          "voices": records}) + "\n")
                journal.flush()
            sleep(15)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("unit", "curriculum", "stage", "workflow"):
        cli.add_argument(f"--{name}", required=True)
    for name in ("run", "journal"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    cli.add_argument("--bank", action="append", required=True)
    cli.add_argument("--reference", action="append", required=True, type=Path)
    cli.add_argument("--takes", type=int, required=True)
    cli.add_argument("--reference-takes", type=int, help="Recordings per clock in each prior receipt")
    cli.add_argument("--fresh-only", action="store_true", help="Follow new recordings in an exact-input reuse run")
    observe(cli.parse_args())
