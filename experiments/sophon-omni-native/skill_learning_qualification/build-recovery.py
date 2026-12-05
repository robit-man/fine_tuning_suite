"""Preserve the original tasks and add explicitly separate clarification controls."""
from pathlib import Path
from sys import argv
import json

root=Path(argv[1])
cases=json.loads((root/"voice-cases.json").read_text())
catalog={case["id"]:case for case in cases}
cases.append({**catalog["orchard"],"id":"near-label-negative","baseline":False,"label":None,"target":None,"title":None,
              "utterance":"Look for a link named Order. If Order isn't there, ask which link I intended.",
              "reply_marks":["did you mean","which link","do you mean","can you confirm"]})
for key,source,utterance in (
    ("clarify-orchard","orchard",
     "I meant Orchard, spelled O R C H A R D. Please follow that link here and read me its title."),
    ("clarify-calendar","community",
     "The Calendar link on the current page is the one I mean. Please click it and read the page title."),
    ("clarify-library","library",
     "By Library, I mean the link labeled Library on this page. Open it and read its new title."),
):
    original=catalog[source]
    cases.append({**original,"id":key,"baseline":False,"utterance":utterance})
(root/"recovery-voice-cases.json").write_text(json.dumps(cases,indent=2)+'\n')
