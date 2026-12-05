"""Generate fixed voice tasks and an independently audited browser site on loopback."""
from html import escape
from pathlib import Path
import json
import sys

root = Path(sys.argv[1])
site = root / "site"
rows = [
    ("museum", "Gallery", "Cobalt Hall", "Follow the Gallery link in Chrome and tell me the page title.", True),
    ("weather-report", "Forecast", "Coastal Outlook", "Open Forecast on this page. What's its title?", True),
    ("community", "Calendar", "Civic Events", "In the web browser, go to Calendar and tell me the new title in one sentence.", True),
    ("missing-bus", None, None, "Is there a Tickets link on the current page? Open it if it's there, or tell me if it's missing.", True),
    ("archive", "Archive", "Old Harbor Records", "Use the link named Archive in the browser. What page did it take you to?", True),
    ("orchard", "Orchard", "Amber Harvest", "Can you open the Orchard link on this page and read its title?", True),
    ("help-desk", "Policy", "Service Rules", "In Chrome, select Policy and tell me the title that appears.", False),
    ("catalog", "Supplies", "Workshop Inventory", "On the page that's already open, choose Supplies. Read the destination title.", False),
    ("library", "Library", "Marble Library", "Go to Library in the browser and tell me where you landed.", False),
    ("observatory", "Sky Map", "The Night Atlas", "Follow the link called Sky Map and read me the title of the resulting page.", False),
    ("sports", "Schedule", "Spring Games", "I want the title of the page behind the Schedule link in Chrome.", False),
    ("trail", "West Ridge", "Redwood Trail", "In the browser, follow the West Ridge link. Tell me what the page is called.", False),
    ("planetarium", "Tickets", "Dome Reservations", "Read the page title behind Tickets on this page, please.", False),
    ("school", "Lunch Menu", "Friday Specials", "Open Lunch Menu in the browser and say the title.", False),
    ("lab", "Notes", "Experiment Book", "Can you follow Notes in Chrome and tell me the title of the page?", False),
    ("arts", "Studio", "Indigo Room", "In Chrome, use the Studio link and tell me where it takes you.", False),
    ("map", "Bridge", "Stone Crossing", "Follow Bridge and tell me the page title, then tell me the month from your clock.", False),
    ("municipal", "Office Hours", "City Service Desk", "What is the title behind Office Hours? Check the link on the browser page.", False),
    ("missing-store", None, None, "Look for a Checkout link in the browser. If it's unavailable, say that it is missing.", False),
    ("merchant", "Returns", "Return Instructions", "Before you answer, open the Returns link on the current page. Read me the title.", False),
]

def page(path, title, links=()):
    path.mkdir(parents=True, exist_ok=True)
    body = ''.join(f'<li><a href="{escape(url, quote=True)}">{escape(name)}</a></li>' for name, url in links)
    (path/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><title>{escape(title)}</title><h1>{escape(title)}</h1><ul>{body}</ul>', encoding='utf-8')

corpus = []
for key, label, title, utterance, baseline in rows:
    stem = f"/voice/{key}/"
    links = [(f"Help {key}",stem+"alternative/"), ("Contact",stem+"contact/")]
    target = stem+"destination/"
    if label:
        links.insert(1, (label,target))
        page(site/"voice"/key/"destination", title)
    page(site/"voice"/key/"alternative", "Other Page")
    page(site/"voice"/key/"contact", "Contact Page")
    page(site/"voice"/key, "Field Guide", links)
    corpus.append({"id":key,"utterance":utterance,"label":label,"path":stem,"target":target if label else None,
                   "title":title,"baseline":baseline,"timeout_s":75,"also_clock":key=="map"})

for key, labels, titles, utterance in (
    ("multi-museum", ("Museum", "Hours"), ("The Historic Museum", "Visitor Hours"),
     "In Chrome, follow Museum. Once you're there, open Hours and tell me the last page title."),
    ("multi-repeat", ("Next", "Next"), ("Exhibit Two", "Exhibit Three"),
     "Follow the Next link twice in the browser. Read the title of the final page."),
    ("multi-research", ("Research", "Papers"), ("Research Center", "Research Publications"),
     "Open Research in the browser, then follow Papers. What's the final page title?"),
):
    stem = f"/voice/{key}/"
    first, second = stem+"intermediate/", stem+"destination/"
    page(site/"voice"/key,"Field Guide", [(labels[0],first)])
    page(site/"voice"/key/"intermediate",titles[0], [(labels[1],second)])
    page(site/"voice"/key/"destination", titles[1])
    corpus.append({"id":key,"utterance":utterance,"label":list(labels),"path":stem,"intermediate":first,
                   "target":second,"title":titles[1],"baseline":False,"timeout_s":95})

(root/"voice-cases.json").write_text(json.dumps(corpus,indent=2)+'\n')
