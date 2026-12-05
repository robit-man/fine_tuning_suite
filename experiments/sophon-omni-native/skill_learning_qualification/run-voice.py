"""Qualify caller behavior in the existing deployed service, plus actual browser effects."""
from pathlib import Path
import argparse
from collections import Counter
import json
from hashlib import sha256
import subprocess
import time
import httpx
from urllib.parse import urlsplit

from replay_live_voice import SERVICE, events, fixture_pcm, inject, journal, received_case, SophonSpeech
from sophon_harness.tools import PortalTools


def requests(raw):
    return [line.split('"GET ',1)[1].split(" ",1)[0] for line in raw.splitlines() if '"GET ' in line]


parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=("baseline", "candidate", "fresh"))
parser.add_argument("--profile", type=Path, required=True)
parser.add_argument("--site-log", type=Path, required=True)
parser.add_argument("--corpus", type=Path, required=True)
parser.add_argument("--only", nargs="+")
args = parser.parse_args()
profile = json.loads(args.profile.read_text())
run_id = subprocess.check_output(["systemctl","--user","show",SERVICE,"-p","InvocationID","--value"],text=True).strip()
ready = events(f"_SYSTEMD_INVOCATION_ID={run_id}", "--grep", '"event": "voice_validation_ready"')[-1]
assert Path(ready["socket"]).is_socket()
owner = Path.home()/".local/share/sophon-standalone"
talker = SophonSpeech(profile["speech_worker_url"], voice=profile.get("voice"))
corpus = json.loads(args.corpus.read_text())
print(json.dumps({"phase": args.mode, "invocation":run_id, "cases":len(corpus)}), flush=True)
with PortalTools("http://127.0.0.1:18214",owner/"portal.token",tool_timeout_s=20) as gateway:
    for case in corpus:
        if (args.only and case["id"] not in args.only) or (args.mode=="baseline" and not case.get("baseline",False)):
            continue
        before_bytes = args.site_log.stat().st_size
        start_url = "http://127.0.0.1:8083" + case["path"]
        for attempt in range(2):
            try:
                initial = gateway._browser({"action":"navigate", "url":start_url})
                if initial.get("rendered") is True and initial.get("url")==start_url:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(2)
        else:
            fields={"id":case["id"],"type":"missing" if not case["target"] else "chain" if case.get("intermediate") else "link",
                    "phase":args.mode,"fixture_error":"browser_seed_failed","input_sha256":None,"passed":False,
                    "effect_pass":False,"spoken_pass":False,"settled":False,"clock_pass":False,"journey":[],
                    "tool_calls":{},"effect_receipts":[],"one_call_per_hop":False,"verified_skill_calls":0,"timing":[]}
            print(json.dumps(fields),flush=True)
            continue
        cache_dir = args.corpus.parent / "audio-cache"
        cache_dir.mkdir(mode=0o700, exist_ok=True)
        key = sha256(case["utterance"].encode()).hexdigest()
        cached = cache_dir / (key + ".pcm")
        if cached.is_file():
            pcm = cached.read_bytes()
        else:
            pcm, _ = fixture_pcm(talker,profile["language"],case["utterance"])
            cached.write_bytes(pcm)
        cursor = json.loads(journal("-n","1","-o","json"))["__CURSOR"]
        inject(ready["socket"],ready["frame_bytes"],pcm)
        result = received_case({"id":case["id"]},cursor,case["timeout_s"])
        if "generation" not in result:
            heard = [entry["generation"] for entry in result["events"] if entry.get("event")=="voice_transcript"]
            generation = heard[0] if heard else None
        else:
            generation = result["generation"]
        records = [row for row in result["events"] if generation is not None and row.get("generation")==generation]
        seen_requests = requests(args.site_log.read_bytes()[before_bytes:].decode())
        journey = [url for url in seen_requests if url not in (case["path"], "/favicon.ico")]
        visited = case["target"] in journey and (not case.get("intermediate") or
                  case["intermediate"] in journey and journey.index(case["intermediate"]) < journey.index(case["target"]))
        ended = any(row.get("event")=="turn_complete" for row in records)
        final_url = None
        if ended:
            try:
                final_url = urlsplit(gateway._browser({"action":"snapshot"}).get("url", ""))
            except httpx.HTTPError:
                pass
        same_fixture_origin = final_url is not None and final_url.netloc == "127.0.0.1:8083"
        final_path = final_url.path if same_fixture_origin else None
        if not case["target"]:
            visited = not journey and final_path == case["path"]
        else:
            visited = visited and (not ended or final_path == case["target"])
        replies = " ".join(row["text"] for row in records if row.get("event")=="voice_reply_prepared")
        replied = bool(replies)
        if case["title"]:
            replied = case["title"].casefold() in replies.casefold()
        else:
            marks = case.get("reply_marks", ("missing", "isn't", "not present", "no ", "couldn't find"))
            replied = any(token in replies.casefold() for token in marks)
        counts = Counter(name for row in records if row.get("event")=="tool_call" for name in row.get("names",[]))
        successes = [row for row in records if row.get("event")=="tool_result"]
        required_clock = not case.get("also_clock") or any(row["name"] == "get_current_time" and row["status"]=="ok" for row in successes)
        confirmed = sum(1 for row in successes if row.get("skill_effect_verified") is True and row["name"]=="follow_verified_browser_link")
        scalar = {key: [{field: row[field] for field in fields if field in row} for row in records if row.get("event")==event]
            for key,event,fields in (
                ("heard", "voice_transcript", ("transcript","source")),
                ("requests", "voice_model_request", ("tools","tool_choice","workflows")),
                ("effect_receipts", "tool_result", ("name","status","error_code","skill_effect_verified","action","final_action","http_status")),
                ("timing", "first_non_silent_pcm", ("after_turn_commit_s",)),
                ("reply_ready_timing", "voice_reply_prepared", ("after_turn_commit_s",))
            )}
        print(json.dumps({"id":case["id"],"type":"chain" if case.get("intermediate") else "link" if case["target"] else "missing",
            "phase":args.mode,"generation":generation,"final_fixture_path":final_path,"input_sha256":sha256(pcm).hexdigest(),"tool_calls":counts,"verified_skill_calls":confirmed,
            "expected_paths":[path for path in (case.get("intermediate"),case["target"]) if path],
            "journey":journey,"effect_pass":visited,"spoken_pass":replied,"settled":ended,"clock_pass":required_clock,
            "one_call_per_hop":bool(confirmed and counts==Counter({"follow_verified_browser_link":confirmed})
                                     and confirmed==(2 if case.get("intermediate") else 1)),
            "passed":visited and replied and ended and required_clock,"spoken_reply":replies,**scalar}, ensure_ascii=False),flush=True)
