"""Exercise the deployed native executor and real Chrome with an isolated skill ledger."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from uuid import uuid4
import json
import sys
import time

from sophon_harness.learned_skills import BrowserLearningTurn, FOLLOW_LINK, SkillStore
from sophon_harness.tools import PortalTools
from training_suite.models.native_turn import NativeToolCall

def row(**value):
    print(json.dumps(value, ensure_ascii=False),flush=True)

stage, log = map(Path,sys.argv[1:3])
cases = {case["id"]:case for case in json.loads((stage/"executor-cases.json").read_text())}
owner = Path.home()/".local/share/sophon-standalone"
focus_origin = "http://127.0.0.1:8083"

def call(gateway,name,arguments,learning=None):
    return gateway.dispatch(NativeToolCall(uuid4().hex,name,arguments),Event(),learning=learning)

def seed(gateway,case):
    url = focus_origin+case["base"]
    result = gateway._browser({"action":"navigate","url":url})
    assert result["rendered"] and result["url"] == url,(case["id"],result.get("error"))

def demonstrate(gateway,case,learning=None):
    seed(gateway,case)
    own_turn = learning is None
    if own_turn:
        learning = BrowserLearningTurn(gateway._browser,gateway.skills)
    observed = call(gateway,"browser_interact",{"action":"snapshot"},learning)
    links = [e for e in observed.data["elements"] if e.get("text")==case["label"]]
    assert len(links)==1, (case["id"],[(e.get("text"),e.get("tag")) for e in observed.data["elements"]])
    got = call(gateway,"browser_interact",{"action":"click","element_id":links[0]["id"]},learning)
    if own_turn:
        learning.settle()
    return got

def attest(gateway,expected,action):
    actual = gateway.skills.status()
    row(kind="lifecycle",id=action,expected=expected,actual=actual,passed=actual["stage"]==expected)

def replay(gateway,case):
    seed(gateway,case)
    before_bytes = log.stat().st_size
    receipt = call(gateway,FOLLOW_LINK,{"label":case["label"]})
    rows = log.read_bytes()[before_bytes:].decode().splitlines()
    visited = [line.split('"GET ',1)[1].split(" ",1)[0]
               for line in rows if '"GET /executor/' in line]
    after = gateway.skills.status()
    error = receipt.data.get("error")
    real_effect_verified = receipt.data.get("skill_effect_verified") is True and case["target"] in visited
    expected = case["expected"]
    if expected=="guarded":
        passed = receipt.status=="error" and error=="skill_link_unconfirmed" and not visited and after["promoted"]
    elif expected=="retired":
        passed = receipt.status=="error" and error=="skill_destination_unverified" and after["stage"]=="retired" and bool(visited)
    else:
        passed = receipt.status=="ok" and real_effect_verified and after["promoted"]
    row(kind="executor",id=case["id"],expected=expected,passed=passed,tool_status=receipt.status,error=error,
        visited=visited,expected_target=case["target"],stage=after["stage"],verified_effect=real_effect_verified)
    return after["stage"]

with TemporaryDirectory(prefix="isolated-skill-",dir=stage) as directory,          PortalTools("http://127.0.0.1:18214",owner/"portal.token",tool_timeout_s=10) as gateway:
    db=Path(directory)/"skill-ledger.sqlite3"
    gateway.skills=SkillStore(db,"owner-evaluation")
    attest(gateway,"unobserved","initial")
    rejected = demonstrate(gateway,cases["redirect"])
    attest(gateway,"unobserved","wrong-destination-cannot-train")
    for name, state in [("one","candidate"),("one","candidate"),("two","promoted")]:
        receipt = demonstrate(gateway,cases[name])
        assert receipt.data.get("skill_effect_verified"),name
        attest(gateway,state,f"observe-{name}-{state}")
    gateway.skills=SkillStore(db, "different-owner")
    attest(gateway,"unobserved","owner-isolation")
    gateway.skills=SkillStore(db,"owner-evaluation")
    attest(gateway,"promoted","reopened-store")
    for name,candidate in cases.items():
        if candidate["expected"]=="retired" or name in {"one","two","restore-one","restore-two"}:
            continue
        stage_after = replay(gateway,candidate)
        if stage_after!="promoted":
            raise RuntimeError(f"unexpected early retirement after {name}")
    replay(gateway,cases["redirect"])
    attest(gateway,"retired","retired-after-redirect")
    for name, state in [("one","candidate"),("two","promoted")]:
        receipt = demonstrate(gateway,cases[name])
        assert receipt.data.get("skill_effect_verified"),name
        attest(gateway,state,f"fresh-repeat-{name}-{state}")
    if not gateway.skills.status()["promoted"]:
        for name in ("restore-one","restore-two"):
            receipt = demonstrate(gateway,cases[name])
            assert receipt.data.get("skill_effect_verified"),name
        attest(gateway,"promoted","distinct-recovery-pages")
    replay(gateway,cases["intentional-interception"])

    gateway.skills=SkillStore(db,"paired-evaluation")
    demonstrate(gateway,{"id":"paired-a-first","base":"/executor/paired-a/","label":"A Link"})
    shared = BrowserLearningTurn(gateway._browser,gateway.skills)
    demonstrate(gateway,{"id":"paired-a-second","base":"/executor/paired-a/","label":"Another Link"},shared)
    demonstrate(gateway,{"id":"paired-b-second","base":"/executor/paired-b/","label":"Other Source Link"},shared)
    shared.settle()
    attest(gateway,"candidate","distinct-counts-without-independent-pair")
