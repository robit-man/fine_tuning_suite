"""Generate budgeted, labeled synthetic training speech from Eleven v4."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener
import wave

from audit_opening_breath import digest, read_pinned
from capture_eleven_reference import NoRedirect, ReferenceCaptureError, STOP_STATUSES, capture_pcm, write_index
from training_suite.observatory.client import report
from voice_parity_requests import OUTPUT_FORMAT, REFERENCE_ROUTES


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def subscription(client, key):
    request = Request("https://api.elevenlabs.io/v1/user/subscription", headers={"xi-api-key": key})
    with client.open(request, timeout=15) as response:
        data = json.load(response)
    return {"character_count": data["character_count"], "character_limit": data["character_limit"],
            "remaining": max(0, data["character_limit"] - data["character_count"]), "read_at": utc_now()}


def register(prompts, prompt_sha):
    rows = []
    model, transport, endpoint = REFERENCE_ROUTES["synthesis"]
    voice_ids = prompts["voices"]
    for cross_voice in (False, True):
        for prompt in prompts["prompts"]:
            plain, cue = prompt["text"], prompt.get("cue")
            anchor = prompt.get("anchor")
            if anchor and plain.count(anchor) != 1:
                raise ValueError(f"Unique cue placement required for {prompt['id']}")
            offset = plain.index(anchor) if anchor else 0
            controlled = plain if cue is None else plain[:offset] + f"[{cue}] " + plain[offset:]
            if prompt.get("terminal"):
                if anchor or not cue:
                    raise ValueError("A terminal cue cannot have a second location")
                offset = len(plain)
                controlled = f"{plain} [{cue}]"
            onsets = []
            for word in prompt["onsets"]:
                indices = [match.start() for match in re.finditer(r"(?<!\w)" + re.escape(word) + r"(?!\w)", plain)]
                if len(indices) != 1:
                    raise ValueError(f"Unique onset annotation required for {prompt['id']}: {word}")
                onsets.append({"word": word, "character_index": indices[0]})
            preferred = prompt["voice"]
            for voice in voice_ids:
                if (voice != preferred) != cross_voice:
                    continue
                rows.append({"id": f"{prompt['id']}-{voice}", "script_family": prompt["family"], "speaker": voice,
                             "provider_voice_id": voice_ids[voice], "text": plain, "synthetic": True,
                             "split": "train", "language": "en", "requested_style": prompt["style"],
                             "requested_strength": prompt["strength"], "requested_cue": cue,
                             "cue_character_index": offset if cue else None, "target_onsets": onsets,
                             "payload": {"text": controlled, "model_id": model, "language_code": "en"},
                             "estimated_characters": len(controlled)})
    if len(rows) != len({row["id"] for row in rows}):
        raise ValueError("Corpus request identifiers must be unique")
    return {"schema": "phosphor-eleven-synthetic-voice-v1", "prompt_sha256": prompt_sha, "model_id": model,
            "provider": "ElevenLabs", "endpoint": endpoint, "transport": transport,
            "output_format": OUTPUT_FORMAT, "sample_rate_hz": 24000, "rows": rows}


def run(args):
    prompts = read_pinned(args.prompts, args.prompts_sha256)
    plan = register(prompts, args.prompts_sha256)
    key = args.api_key_file.read_text().strip()
    if not key:
        raise ValueError("Provider credential file is empty")
    client = build_opener(NoRedirect())
    args.out.mkdir(mode=0o700, exist_ok=True)
    with (args.out / ".capture.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return capture(args, client, key, plan)


def capture(args, client, key, plan):
    plan_file = args.out / "request-plan.json"
    journal = args.out / "attempts.json"
    audio_dir = args.out / "audio"
    audio_dir.mkdir(mode=0o700, exist_ok=True)
    if plan_file.exists() and json.loads(plan_file.read_bytes()) != plan:
        raise ValueError("A resumed capture must use its original plan")
    write_index(plan_file, plan)
    attempted = json.loads(journal.read_bytes()) if journal.exists() else {}
    for item in attempted.values():
        if item["status"] == "captured" and digest(args.out / item["file"]) != item["sha256"]:
            raise ValueError("Previously captured corpus audio changed")
    pre = subscription(client, key)
    write_index(args.out / "capture-subscription-before.json", pre)
    budget = min(args.budget, pre["remaining"])
    rows = plan["rows"]
    workflow = {"curriculum": "phosphor-voice", "stage": getattr(args, "stage", "parity-eleven-synthetic-onset-corpus"), "kind": "collection",
                "title": "Generate labeled Eleven v4 synthetic speech for onset and emotion training",
                "total": len(rows), "unit": "takes", "resources": [f"path:{args.out}"]}
    count = sum(row["status"] == "captured" for row in attempted.values())
    report(args.workflow, **workflow, status="running", done=count, log=f"Available capture budget is {budget} characters.")
    spent = 0
    for row in rows:
        take_id, cost = row["id"], row["estimated_characters"]
        if take_id in attempted or spent + cost > budget:
            continue
        spent += cost
        item = attempted[take_id] = {"status": "submitted", "submitted_at": utc_now(), "request_characters": cost}
        write_index(journal, attempted)
        try:
            pcm, first, last, request_id = capture_pcm(client, row["provider_voice_id"], plan, key, row["payload"])
            target = audio_dir / f"{take_id}.wav"
            with wave.open(str(target), "wb") as out:
                out.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                out.writeframes(pcm)
            item.update(status="captured", file=f"audio/{take_id}.wav", sha256=digest(target), samples=len(pcm) // 2,
                        first_pcm_ms=first, final_pcm_ms=last, provider_request_id=request_id)
            count += 1
        except (HTTPError, URLError, ReferenceCaptureError, TimeoutError) as error:
            code = getattr(error, "code", None)
            item.update(status="failed", error=type(error).__name__, http_status=code)
            write_index(journal, attempted)
            print(f"{take_id} failed ({type(error).__name__}, HTTP {code})", flush=True)
            if code in STOP_STATUSES or getattr(error, "stop", False) or code is None:
                break
        write_index(journal, attempted)
        print(f"{count}/{len(rows)} {take_id} {item['status']}", flush=True)
        report(args.workflow, **workflow, status="running", done=count, log=f"Latest request {item['status']}. Planned request characters used {spent}.")
    captured = [{**row, **attempted[row["id"]], "label_status": "requested_delivery_pending_listening_review"}
                for row in rows if row["id"] in attempted and attempted[row["id"]]["status"] == "captured"]
    write_index(args.out / "corpus.json", {"schema": plan["schema"], "model_id": plan["model_id"],
                                         "request_plan_sha256": digest(plan_file), "registered_takes": len(rows),
                                         "captures": captured, "synthetic": True})
    post = subscription(client, key)
    write_index(args.out / "capture-subscription-after.json", post)
    status = "done" if count == len(rows) else "waiting" if count else "failed"
    report(args.workflow, **workflow, status=status, done=count,
           log=f"{count} source-level WAVs sealed from {len(rows)} registered requests. Remaining provider allowance {post['remaining']}. Requested cues await perceptual review.")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("prompts", "api-key-file", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--prompts-sha256", required=True)
    cli.add_argument("--workflow", default="phosphor-voice-eleven-synthetic-corpus")
    cli.add_argument("--stage", default="parity-eleven-synthetic-onset-corpus")
    cli.add_argument("--budget", type=int, required=True)
    args = cli.parse_args()
    if args.budget < 1:
        cli.error("Use a positive character budget")
    run(args)
