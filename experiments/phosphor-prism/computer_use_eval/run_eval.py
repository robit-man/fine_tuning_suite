"""Prism computer-use eval: render the frozen spoken requests, then replay them into a native acoustic backend.

  render  --talker ws://127.0.0.1:PORT/tts --out DIR      Talker renders of every prompt (16 kHz WAV + manifest)
  site    --port PORT --log FILE                          serve Cove Supply and log every request
  run     --audio DIR --url WS --token FILE --display :N --site-port PORT --site-log FILE
          --workspace DIR --out DIR [--only ID ...]       one fresh session per case, scored by effects

The backend must run its computer tool on the same virtual display (PHOSPHOR_COMPUTER_DISPLAY) and its
harness portal on --workspace. Each case resets the workspace and restarts Firefox on the case's start page.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

from websockets.asyncio.client import connect

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sophon-omni-native"))

from score import score  # noqa: E402
from tasks import WORKSPACE, cases  # noqa: E402

RATE = 16_000
CASE_SECONDS = int(os.environ.get("CUE_CASE_SECONDS", "420"))
FIREFOX_PREFS = """user_pref("browser.aboutwelcome.enabled", false);
user_pref("browser.startup.homepage_override.mstone", "ignore");
user_pref("startup.homepage_welcome_url", "");
user_pref("datareporting.policy.dataSubmissionEnabled", false);
user_pref("browser.shell.checkDefaultBrowser", false);
user_pref("browser.tabs.warnOnClose", false);
user_pref("browser.sessionstore.resume_from_crash", false);
user_pref("toolkit.telemetry.reportingpolicy.firstRun", false);
user_pref("trailhead.firstrun.didSeeAboutWelcome", true);
user_pref("browser.newtabpage.enabled", false);
"""


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(args) -> None:
    from training_suite.sophon_speech import SophonSpeech, render_sophon_pcm16

    worker = SophonSpeech(args.talker)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for case in cases():
        wav = args.out / f"{case['id']}.wav"
        if not wav.exists():
            pcm = render_sophon_pcm16(worker, case["prompt"], "en", sample_rate=RATE)
            with wave.open(str(wav), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(RATE)
                handle.writeframes(pcm)
        manifest.append({"id": case["id"], "prompt": case["prompt"], "wav": wav.name, "sha256": sha(wav)})
        print(case["id"], flush=True)
    (args.out / "manifest.json").write_text(json.dumps({"talker": "original Sophon Talker, pinned voice",
                                                        "cases": manifest}, indent=1))


def reset_workspace(root: Path) -> None:
    for child in root.iterdir():
        shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
    for name, content in WORKSPACE.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


# Snap Firefox can only open a profile under its own snap folder.
FIREFOX_PROFILE = Path.home() / "snap/firefox/common/prism-computer-eval-profile"


class Firefox:
    def __init__(self, display: str, root: Path):
        self.env = {**os.environ, "DISPLAY": display, "MOZ_ENABLE_WAYLAND": "0"}
        self.env.pop("WAYLAND_DISPLAY", None)
        self.root = root
        self.process = None

    def restart(self, url: str, title: str | None = "Cove Supply") -> None:
        self.stop()
        profile = FIREFOX_PROFILE
        for _ in range(20):
            shutil.rmtree(profile, ignore_errors=True)
            if not profile.exists():
                break
            time.sleep(0.5)
        profile.mkdir(parents=True)
        (profile / "user.js").write_text(FIREFOX_PREFS)
        self.process = subprocess.Popen(
            ["firefox", "--no-remote", "--new-instance", "--profile", str(profile), "--width", "1280",
             "--height", "800", url], env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            found = subprocess.run(["xdotool", "search", "--onlyvisible", "--name", title or "Mozilla Firefox"], env=self.env,
                                   capture_output=True, text=True)
            if found.stdout.strip():
                window = found.stdout.split()[0]
                subprocess.run(["xdotool", "windowmove", window, "0", "0", "windowsize", window, "1280", "800"],
                               env=self.env, capture_output=True)
                time.sleep(1.5)
                return
            time.sleep(0.5)
        raise RuntimeError("Firefox did not show the start page")

    def stop(self) -> None:
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None
        # The snap launcher exits before the browser it started; end every process still using the profile.
        pattern = str(FIREFOX_PROFILE)
        subprocess.run(["pkill", "-TERM", "-f", pattern], capture_output=True)
        for _ in range(20):
            if subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode != 0:
                return
            time.sleep(0.5)
        subprocess.run(["pkill", "-KILL", "-f", pattern], capture_output=True)
        time.sleep(1)


async def replay(url: str, token: str, wav: Path) -> tuple[list[dict], str, bytes]:
    """One spoken turn; waits out a full server (close 1013: an abandoned turn still decoding) for up to 10 minutes."""
    from websockets.exceptions import ConnectionClosedError

    for wait in [5, 10, 20, 30, 45, 60, 60, 90, 120, 160]:
        try:
            return await _replay(url, token, wav)
        except ConnectionClosedError as error:
            if getattr(error.rcvd, "code", None) != 1013:
                raise
            print(json.dumps({"retry": "acoustic session capacity", "wait_s": wait}), file=sys.stderr, flush=True)
            await asyncio.sleep(wait)
    return await _replay(url, token, wav)


async def _replay(url: str, token: str, wav: Path) -> tuple[list[dict], str, bytes]:
    from probe_native_acoustic_websocket import read_pcm_fixture, stage_and_commit
    from training_suite.sophon_acoustic_websocket import OUTPUT_HEADER

    fixture = read_pcm_fixture(wav)
    events, output, status = [], bytearray(), "timeout"
    headers = {"Authorization": f"Bearer {token}"}
    async with connect(url, proxy=None, max_size=1 << 20, close_timeout=2, additional_headers=headers) as socket:
        ready = json.loads(await socket.recv())
        if ready["type"] != "session.ready":
            raise RuntimeError("unexpected acoustic protocol")
        generation, committed, _, _ = await stage_and_commit(socket, fixture, 0)
        try:
            async with asyncio.timeout(CASE_SECONDS):
                while True:
                    message = await socket.recv()
                    if isinstance(message, bytes):
                        output.extend(message[OUTPUT_HEADER.size:])
                        continue
                    event = json.loads(message)
                    event["elapsed_s"] = round(time.monotonic() - committed, 2)
                    events.append(event)
                    if event["type"] == "response.done":
                        status = event.get("status", "unknown")
                        break
            await socket.send(json.dumps({"type": "playback.finished", "generation": generation}))
            await asyncio.wait_for(socket.recv(), timeout=10)
        except TimeoutError:
            pass
    return events, status, bytes(output)


def read_requests(log: Path, offset: int) -> list[dict]:
    if not log.exists():
        return []
    with log.open() as handle:
        handle.seek(offset)
        return [json.loads(line) for line in handle if line.strip()]


def run(args) -> None:
    token = args.token.read_text().strip()
    manifest = {row["id"]: row for row in json.loads((args.audio / "manifest.json").read_text())["cases"]}
    args.out.mkdir(parents=True, exist_ok=False)
    firefox = Firefox(args.display, args.out)
    outcomes = []
    try:
        for case in cases():
            if args.only and case["id"] not in args.only:
                continue
            wav = args.audio / manifest[case["id"]]["wav"]
            if sha(wav) != manifest[case["id"]]["sha256"]:
                raise ValueError(f"audio pin mismatch: {case['id']}")
            reset_workspace(args.workspace)
            firefox.restart(f"http://127.0.0.1:{args.site_port}{case['start']}")
            offset = args.site_log.stat().st_size if args.site_log.exists() else 0
            started = time.time()
            events, status, speech = asyncio.run(replay(args.url, token, wav))
            if speech:
                with wave.open(str(args.out / f"{case['id']}.reply.wav"), "wb") as handle:
                    handle.setnchannels(1)
                    handle.setsampwidth(2)
                    handle.setframerate(24_000)
                    handle.writeframes(speech)
            time.sleep(1)
            requests = read_requests(args.site_log, offset)
            outcome = {"id": case["id"], "kind": case["kind"], "seconds": round(time.time() - started, 1),
                       **score(case, events=events, requests=requests, workspace=args.workspace, status=status)}
            files = {path.relative_to(args.workspace).as_posix(): path.read_text(errors="replace")[:2000]
                     for path in sorted(args.workspace.rglob("*")) if path.is_file()}
            (args.out / f"{case['id']}.json").write_text(json.dumps({"case": case, "events": events, "requests": requests,
                                                                      "workspace": files, "outcome": outcome}, indent=1))
            outcomes.append(outcome)
            print(json.dumps({k: outcome[k] for k in ("id", "passed", "seconds", "tool_calls")}), flush=True)
    finally:
        firefox.stop()
    summary = {"cases": len(outcomes), "by_kind": {}}
    for kind in ("browser", "file", "no_action"):
        rows = [row for row in outcomes if row["kind"] == kind]
        summary["by_kind"][kind] = {"passed": sum(row["passed"] for row in rows), "of": len(rows)}
    rows = [row for row in outcomes if row["kind"] != "no_action"]
    summary["computer_use"] = {"passed": sum(row["passed"] for row in rows), "of": len(rows)}
    summary["unwanted_tool_calls"] = sum(bool(row["tool_calls"]) for row in outcomes if row["kind"] == "no_action")
    summary["outcomes"] = outcomes
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "outcomes"}), flush=True)


def reset_to(root: Path, files: dict[str, str]) -> None:
    for child in root.iterdir():
        shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


def served_world(port: int, case: dict) -> None:
    """Refuse to run an episode unless the site serves this episode's world (not the frozen eval site)."""
    import re
    from urllib.request import urlopen

    expected = re.search(r"<title>(.*?)</title>", case["pages"][case["start"]]).group(1)
    with urlopen(f"http://127.0.0.1:{port}{case['start']}", timeout=5) as response:
        page = response.read().decode("utf-8", "replace")
    served = re.search(r"<title>(.*?)</title>", page)
    if not served or served.group(1) != expected:
        raise RuntimeError(f"the site serves {served.group(1) if served else 'no page'!r}, not this world's "
                           f"{expected!r}; start it with --world")


def collect(args) -> None:
    """Training episodes: randomized worlds, Talker-rendered requests, scored like the eval, rounds traced."""
    from train_tasks import episode
    from training_suite.sophon_speech import SophonSpeech, render_sophon_pcm16

    token = args.token.read_text().strip()
    talker = SophonSpeech(args.talker)
    args.out.mkdir(parents=True, exist_ok=True)
    firefox = Firefox(args.display, args.out)
    rounds = args.trace / "rounds.jsonl"
    try:
        for seed in range(args.first_seed, args.first_seed + args.episodes):
            # requests that need no tool get one more sample, so a failed one more often has a passing twin
            if args.kinds and episode(seed)["kind"] not in args.kinds:
                continue
            tries = args.attempts + (1 if episode(seed)["kind"] == "no_action" else 0)
            if args.teacher_case is not None:
                from teacher_solutions import solution

                # one scripted demonstration per seed that has a solution
                tries = 1 if solution(episode(seed)) else 0
            for attempt in range(tries):
                label = "t" if args.teacher_case is not None else attempt
                receipt = args.out / f"train-{seed}-{label}.json"
                if receipt.exists():
                    continue
                case = episode(seed)
                wav = args.out / "audio" / f"train-{seed}.wav"
                if not wav.exists():
                    wav.parent.mkdir(exist_ok=True)
                    pcm = render_sophon_pcm16(talker, case["prompt"], "en", sample_rate=RATE)
                    with wave.open(str(wav), "wb") as handle:
                        handle.setnchannels(1)
                        handle.setsampwidth(2)
                        handle.setframerate(RATE)
                        handle.writeframes(pcm)
                args.world.write_text(json.dumps({"pages": case["pages"], "search": case["search"]}))
                served_world(args.site_port, case)
                reset_to(args.workspace, case["workspace"])
                firefox.restart(f"http://127.0.0.1:{args.site_port}{case['start']}", title=None)
                offset = args.site_log.stat().st_size if args.site_log.exists() else 0
                first_round = sum(1 for _ in rounds.open()) if rounds.exists() else 0
                started = time.time()
                if args.teacher_case is not None:
                    args.teacher_case.write_text(json.dumps(case))
                try:
                    events, status, _ = asyncio.run(replay(args.url, token, wav))
                finally:
                    if args.teacher_case is not None:
                        args.teacher_case.unlink(missing_ok=True)
                time.sleep(1)
                requests = read_requests(args.site_log, offset)
                outcome = {"id": case["id"], "attempt": label, "kind": case["kind"],
                           "seconds": round(time.time() - started, 1),
                           **score(case, events=events, requests=requests, workspace=args.workspace, status=status)}
                last_round = sum(1 for _ in rounds.open()) if rounds.exists() else 0
                archive = args.out / "shots"
                archive.mkdir(exist_ok=True)
                for event in events:  # the server keeps only its newest screenshots; training needs every one
                    shot = (event.get("data") or {}).get("screenshot") if isinstance(event.get("data"), dict) else None
                    path = Path(shot["path"]) if isinstance(shot, dict) and shot.get("path") else None
                    if path is not None and path.is_file() and not (archive / path.name).exists():
                        shutil.copy2(path, archive / path.name)
                files = {p.relative_to(args.workspace).as_posix(): p.read_text(errors="replace")[:2000]
                         for p in sorted(args.workspace.rglob("*")) if p.is_file()}
                slim = {k: v for k, v in case.items() if k not in ("pages",)}
                receipt.write_text(json.dumps({"case": slim, "teacher": args.teacher_case is not None,
                                               "wav": str(wav), "events": events, "requests": requests,
                                               "workspace": files, "rounds": [first_round, last_round],
                                               "outcome": outcome}, indent=1))
                print(json.dumps({k: outcome[k] for k in ("id", "attempt", "kind", "passed", "seconds")}), flush=True)
    finally:
        firefox.stop()


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("render")
    one.add_argument("--talker", required=True)
    one.add_argument("--out", type=Path, required=True)
    one = commands.add_parser("site")
    one.add_argument("--port", type=int, required=True)
    one.add_argument("--log", type=Path, required=True)
    one.add_argument("--world", type=Path)
    one = commands.add_parser("run")
    for name in ("audio", "token", "site_log", "workspace", "out"):
        one.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    one.add_argument("--url", required=True)
    one.add_argument("--display", required=True)
    one.add_argument("--site-port", type=int, required=True)
    one.add_argument("--only", nargs="*")
    one = commands.add_parser("collect")
    for name in ("token", "site_log", "workspace", "out", "trace", "world"):
        one.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    one.add_argument("--url", required=True)
    one.add_argument("--talker", required=True)
    one.add_argument("--display", required=True)
    one.add_argument("--site-port", type=int, required=True)
    one.add_argument("--first-seed", type=int, required=True)
    one.add_argument("--episodes", type=int, required=True)
    one.add_argument("--attempts", type=int, default=2)
    one.add_argument("--kinds", nargs="*", default=None, help="only seeds of these kinds (browser, file, no_action)")
    one.add_argument("--teacher-case", type=Path, help="scripted demonstrations: the case file teacher_serve.py reads")
    args = parser.parse_args()
    if args.command == "site":
        from cove_site import serve

        serve(args.port, args.log, args.world)
    else:
        {"render": render, "run": run, "collect": collect}[args.command](args)


if __name__ == "__main__":
    main()
