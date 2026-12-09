"""Cove Supply: a small local shop site for the Prism computer-use eval.

Every request, with its form fields, is appended to a JSONL log so a task is scored by what actually reached
the server (a submitted form, an opened page), never by what the model says it did.
"""

from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

STYLE = "font:20px sans-serif;max-width:900px;margin:24px auto;line-height:1.5"
NAV = ("<nav style='margin-bottom:18px'><a href='/index.html'>Home</a> | <a href='/catalog.html'>Catalog</a> | "
       "<a href='/schedule.html'>Schedule</a> | <a href='/contact.html'>Contact</a> | "
       "<a href='/newsletter.html'>Newsletter</a> | <a href='/orders.html'>Orders</a> | "
       "<a href='/settings.html'>Settings</a> | <a href='/archive.html'>Archive</a> | "
       "<a href='/notice.html'>Notice</a></nav>")
ITEMS = {
    "brass-lantern": ("Brass lantern", 42, "polished gold"),
    "copper-kettle": ("Copper kettle", 31, "rose copper"),
    "linen-apron": ("Linen apron", 18, "sage green"),
    "cedar-crate": ("Cedar crate", 27, "natural cedar"),
}
FILLER = ("The harbor market opens early and the stalls fill with rope, tin cups, wool caps and jars of honey. "
          "Volunteers sweep the pier before the first ferry. ")


def page(title: str, body: str) -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{title} - Cove Supply</title></head>"
            f"<body style='{STYLE}'><h1>{title}</h1>{NAV}{body}</body></html>")


def pages() -> dict[str, str]:
    rows = "".join(f"<tr><td><a href='/item/{slug}.html'>{name}</a></td><td>${price}</td></tr>"
                   for slug, (name, price, _) in ITEMS.items())
    site = {
        "/index.html": page("Cove Supply", "<p>Welcome to Cove Supply, the harbor shop. Use the links above.</p>"),
        "/catalog.html": page("Catalog", "<form action='/search' method='get'><input name='q' size='30' "
                              "placeholder='Search the catalog'> <button>Search</button></form>"
                              f"<table border='1' cellpadding='8' style='margin-top:18px'>"
                              f"<tr><th>Item</th><th>Price</th></tr>{rows}</table>"),
        "/schedule.html": page("Talk schedule", "".join(
            f"<h2>{talk}</h2><p>{FILLER * 4}</p><p><b>Room:</b> {room}</p>"
            for talk, room in (("Knots for beginners", "Osprey"), ("Mending nets", "Gannet"),
                               ("Reading the weather", "Plover"), ("Lighthouse history", "Tern"),
                               ("Tide Tables", "Heron")))),
        "/contact.html": page("Contact us", "<form action='/submit/contact' method='post'>"
                              "<p>Name <input name='name' size='30'></p><p>Message <input name='message' size='40'>"
                              "</p><button>Send</button></form>"),
        "/newsletter.html": page("Newsletter", "<form action='/submit/newsletter' method='post'><p>Email "
                                 "<input name='email' size='30'></p><button>Subscribe</button></form>"),
        "/orders.html": page("Orders", "<form action='/submit/order' method='post'>"
                             "<p><label><input type='checkbox' name='fragile'> Fragile</label></p>"
                             "<p>Delivery day <select name='day'><option>Monday</option><option>Tuesday</option>"
                             "<option>Wednesday</option><option>Thursday</option><option>Friday</option></select>"
                             "</p><button>Place order</button></form>"),
        "/settings.html": page("Settings", "<p><button onclick=\"show('general')\">General</button> "
                               "<button onclick=\"show('shipping')\">Shipping</button></p>"
                               "<div id='general'><p>Display name <input value='Harbor shopper'></p></div>"
                               "<div id='shipping' style='display:none'><form action='/submit/shipping' "
                               "method='post'><p>Zip code <input name='zip' size='10'></p><button>Save</button>"
                               "</form></div><script>function show(id){for(const t of ['general','shipping'])"
                               "document.getElementById(t).style.display=t===id?'block':'none'}</script>"),
        "/archive.html": page("Archive", "<ul><li><a href='/archive/1979-ledger.html'>1979 ledger</a></li>"
                              "<li><a href='/archive/1987-logbook.html'>1987 logbook</a></li>"
                              "<li><a href='/archive/1994-photos.html'>1994 photos</a></li></ul>"),
        "/archive/1979-ledger.html": page("1979 ledger", "<p>Keeper: Tomas Reyna. Rope sales doubled.</p>"),
        "/archive/1987-logbook.html": page("1987 logbook", "<p>Keeper: Ilse Varga. The fog horn was rebuilt "
                                           "in March.</p>"),
        "/archive/1994-photos.html": page("1994 photos", "<p>Keeper: Dana Okafor. Twelve prints.</p>"),
        "/notice.html": page("Notice", "<p>The back room access code is <b>ORCHID-47</b>.</p>"),
        "/done.html": page("Thank you", "<p>Received.</p>"),
    }
    for slug, (name, price, color) in ITEMS.items():
        site[f"/item/{slug}.html"] = page(name, f"<p>Price: ${price}</p><p>Color: {color}</p>")
    return site


class Handler(BaseHTTPRequestHandler):
    site: dict[str, str] = {}
    log: Path
    world: Path | None = None  # training: {"pages": {path: html}, "search": {item: path}} reread per request

    def current(self) -> tuple[dict[str, str], dict[str, str] | None]:
        if self.world is None:
            return self.site, None
        data = json.loads(self.world.read_text())
        return data["pages"], data["search"]

    def record(self, form: dict) -> None:
        parts = urlsplit(self.path)
        entry = {"t": time.time(), "method": self.command, "path": parts.path,
                 "query": {k: v[-1] for k, v in parse_qs(parts.query).items()}, "form": form,
                 "agent": self.headers.get("User-Agent", "")}
        with self.log.open("a") as handle:
            handle.write(json.dumps(entry) + "\n")

    def send(self, html: str, status: int = 200) -> None:
        body = html.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        self.record({})
        path = urlsplit(self.path).path
        path = "/index.html" if path == "/" else path
        site, search = self.current()
        if path == "/search" and search is not None:
            query = parse_qs(urlsplit(self.path).query).get("q", [""])[-1].casefold().strip()
            hits = "".join(f"<li><a href='{target}'>{name}</a></li>" for name, target in search.items()
                           if query and query in name.casefold())
            return self.send(page("Search results", f"<ul>{hits or '<li>No results</li>'}</ul>"))
        if path == "/search":
            query = parse_qs(urlsplit(self.path).query).get("q", [""])[-1].casefold()
            hits = "".join(f"<li><a href='/item/{slug}.html'>{name}</a></li>" for slug, (name, _, _) in ITEMS.items()
                           if query and query in name.casefold())
            return self.send(page("Search results", f"<ul>{hits or '<li>No results</li>'}</ul>"))
        if path in site:
            return self.send(site[path])
        self.send(page("Not found", ""), 404)

    def do_POST(self):  # noqa: N802
        size = int(self.headers.get("Content-Length", "0"))
        form = {k: v[-1] for k, v in parse_qs(self.rfile.read(size).decode(), keep_blank_values=True).items()}
        self.record(form)
        self.send(self.current()[0]["/done.html"])

    def log_message(self, *args):
        pass


def serve(port: int, log: Path, world: Path | None = None) -> None:
    Handler.site = pages()
    Handler.log = log
    Handler.world = world
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
