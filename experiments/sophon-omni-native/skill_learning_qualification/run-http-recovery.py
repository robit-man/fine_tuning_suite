"""Check the actual deployed browser status contract and learned-action guard."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import time
from uuid import uuid4
import json
import sys
from sophon_harness.learned_skills import FOLLOW_LINK, LinkEvidence, SkillStore
from sophon_harness.tools import PortalTools
from training_suite.models.native_turn import NativeToolCall

origin="http://127.0.0.1:8083"
owner=Path.home()/".local/share/sophon-standalone"
def call(gateway, name, arguments):
    return gateway.dispatch(NativeToolCall(uuid4().hex,name,arguments),Event())

def record(case, status, **values):
    print(json.dumps({"case":case,"passed":status,**values}),flush=True)

stage=Path(sys.argv[1])
with TemporaryDirectory(prefix="http-skill-",dir=stage) as directory, \
         PortalTools("http://127.0.0.1:18214",owner/"portal.token",tool_timeout_s=10) as gateway:
    for label,path,http in (("success","/voice/museum/",None),("missing","/controlled-missing",404),
                            ("unavailable","/controlled-unavailable",503)):
        result=call(gateway,"browser_interact",{"action":"navigate","url":origin+path})
        expected="ok" if http is None else "error"
        actual_http=result.data.get("http_status")
        record(label,result.status==expected and (not http or actual_http==http),
               runtime_status=result.status,http_status=actual_http,rendered=result.data.get("rendered"))
    source=origin+"/http-recovery/"
    gateway.skills=SkillStore(Path(directory)/"controls.sqlite3","http-qualification")
    gateway.skills.observe([(LinkEvidence(origin+"/voice/museum/",origin+"/voice/museum/destination/","a"),time())],"a")
    gateway.skills.observe([(LinkEvidence(origin+"/voice/weather-report/",origin+"/voice/weather-report/destination/","b"),time())],"b")
    assert gateway.skills.status()["promoted"]
    assert call(gateway,"browser_interact",{"action":"navigate","url":source}).status=="ok"
    result=call(gateway,FOLLOW_LINK,{"label":"Reference","final_action":True})
    stage=gateway.skills.status()["stage"]
    record("verified-link-to-http-error",result.status=="error" and stage=="retired",
           runtime_status=result.status,error=result.data.get("error"),stage=stage)
