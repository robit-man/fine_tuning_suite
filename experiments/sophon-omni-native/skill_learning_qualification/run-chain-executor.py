"""Qualify direct multi-hop skill replay with the deployed browser."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import time
from uuid import uuid4
from sys import argv
import json

from sophon_harness.learned_skills import FOLLOW_LINK, LinkEvidence, SkillStore
from sophon_harness.tools import PortalTools
from training_suite.models.native_turn import NativeToolCall

origin="http://127.0.0.1:8083"
owner=Path.home()/".local/share/sophon-standalone"
stage,log=map(Path,argv[1:3])
examples=[
    ("distinct","multi-research","Research",["Papers"],["intermediate/","destination/"],2,None),
    ("repeated-label","multi-repeat","Next",["Next"],["intermediate/","destination/"],2,None),
    ("missing-second","multi-repeat","Next",["Absent"],["intermediate/"],1,"skill_link_unconfirmed"),
    ("wrong-destination","chain-redirect","Start",["Continue"],["intermediate/","destination/","wrong/"],
     1,"skill_destination_unverified"),
]
with TemporaryDirectory(prefix="isolated-chain-",dir=stage) as directory, \
     PortalTools("http://127.0.0.1:18214",owner/"portal.token",tool_timeout_s=18) as gateway:
    gateway.skills=SkillStore(Path(directory)/"chain.sqlite3","chain-qualification")
    for index in ("one","two"):
        src=origin+f"/executor/{index}/"
        gateway.skills.observe([(LinkEvidence(src,src+"target/","fixture"),time())],index)
    assert gateway.skills.status()["promoted"]
    for case,site,first,then,expected,count,error in examples:
        prefix=f"/voice/{site}/"
        url=origin+prefix
        assert gateway._browser({"action":"navigate","url":url})["url"]==url
        offset=log.stat().st_size
        call=NativeToolCall(uuid4().hex,FOLLOW_LINK,{"label":first,"then_follow":then,"final_action":True})
        result=gateway.dispatch(call,Event())
        rows=log.read_bytes()[offset:].decode().splitlines()
        actual=[line.split('"GET ',1)[1].split(" ",1)[0] for line in rows if '"GET '+prefix in line]
        accepted=[prefix+path for path in expected]
        hops=[hop["url"] for hop in result.data.get("verified_hops",[])]
        passed=(actual==accepted and hops==[origin+path for path in accepted[:count]]
                and (result.data.get("skill_effect_verified") is True if error is None
                     else result.status=="error" and result.data.get("error")==error))
        print(json.dumps({"case":case,"passed":passed,"expected_paths":accepted,"actual_paths":actual,
                          "receipt_status":result.status,"verified_hops":hops}),flush=True)
