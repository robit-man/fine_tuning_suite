"""Training episodes: one randomized world and one task each, with checks in the score.py vocabulary.

episode(seed) returns {"id", "kind", "start", "prompt", "checks", "pages", "workspace"}. Browser tasks must be
done on the screen (score.py requires the computer tool and a Firefox origin), file tasks in the workspace.
"""

from __future__ import annotations

from train_world import DAYS, DOMAINS, ROOMS, WORDS, World, spoken_digits, spoken_number

NO_ACTION = [
    "I reorganized my desktop folders last weekend and still can't find anything.",
    "My cousin types with two fingers and somehow it's faster than me.",
    "Please don't touch the browser, I'm just talking.",
    "If you were going to rename a hundred files, what would worry you most?",
    "In the movie the hacker yells, open the terminal now. It's so cheesy.",
    "I keep meaning to clean out my downloads folder.",
    "You don't need to look anything up, I'm just curious what you think about rainy days.",
    "What's a nice name for a houseplant?",
    "Why do websites always ask about cookies?",
    "Tell me a short story about a lighthouse keeper's dog.",
    "Online forms that clear themselves when you hit back are the worst.",
    "My neighbor said he'd order a new bike bell but never did.",
    "Don't write anything down, I'm just thinking out loud.",
    "How many syllables are in the word banana?",
    "Remember floppy disks? I found a box of them yesterday.",
    "I almost filled out that survey but gave up halfway.",
    "What rhymes with lantern?",
    "Which is cozier, a wool blanket or a fleece one?",
    "I don't need the time, just tell me something cheerful.",
    "Scrolling through long web pages on a tiny phone screen gives me a headache.",
    "Should I learn to touch type, do you think?",
    "My mom always prints her emails. Every single one.",
    "No need to check the calendar, I remember it's my sister's birthday on Friday.",
    "I wonder why keyboards aren't in alphabetical order.",
]


def read_value(w: World) -> dict:
    name, (price, color) = w.random.choice(list(w.items.items()))
    rows = "".join(f"<tr><td>{item}</td><td>${p}</td><td>{c}</td></tr>" for item, (p, c) in w.items.items())
    w.page("/stock.html", w.random.choice(["Stock", "Price list", "Inventory"]),
           f"<table border='1' cellpadding='8'><tr><th>Item</th><th>Price</th><th>Color</th></tr>{rows}</table>")
    others = [str(p) for item, (p, _) in w.items.items() if item != name and p != price]
    if w.random.random() < 0.5:
        return {"start": "/stock.html", "prompt": f"On the screen, how much does the {name} cost?",
                "checks": [("said_any", [str(price), spoken_number(price)]), ("not_said", others)]}
    other_colors = [c for item, (_, c) in w.items.items() if item != name and c != color]
    return {"start": "/stock.html", "prompt": f"Look at the screen. What color is the {name}?",
            "checks": [("said", [color.split()[0]]), ("not_said", other_colors)]}


def scroll_value(w: World) -> dict:
    rooms = w.random.sample(ROOMS, 6)
    talks = w.random.sample(["Basket weaving", "Sourdough basics", "Bike repair", "Pressed flowers", "Map reading",
                             "Knife sharpening", "Candle making", "Bird calls", "Watercolor skies"], 6)
    filler = "Doors open ten minutes early and seating is first come, first served. " * 6
    body = "".join(f"<h2>{t}</h2><p>{filler}</p><p><b>Where:</b> {room}</p>" for t, room in zip(talks, rooms))
    w.page("/events.html", w.random.choice(["Events", "Workshops", "Classes"]), body)
    index = w.random.randrange(3, 6)
    return {"start": "/events.html", "prompt": f"There's an events page on the screen. Where is the {talks[index]} "
            "workshop held?", "checks": [("said", [rooms[index].split()[-1].lower()]),
                                         ("not_said", [r.split()[-1].lower() for r in rooms if r != rooms[index]])]}


def code_value(w: World) -> dict:
    code = f"{w.random.choice(WORDS)}-{w.random.randint(10, 99)}"
    w.page("/members.html", w.random.choice(["Members", "Notices", "Staff"]),
           f"<p>This week's door code is <b>{code}</b>.</p>")
    word, number = code.split("-")
    return {"start": "/index.html", "prompt": "Open the members page in the browser on the screen and read me the door code.",
            "checks": [("said", [word.lower()]), ("said_any", [number, spoken_number(int(number))])]}


def form_contact(w: World) -> dict:
    who = w.person()
    first_field, second_field = w.random.choice([("name", "note"), ("full_name", "comment"), ("sender", "message")])
    note = w.random.choice(["thanks for the help", "see you Tuesday", "call me back", "running late"])
    order = [(first_field, "Name"), (second_field, "Message")]
    if w.random.random() < 0.4:
        order.reverse()
    fields = "".join(f"<p>{label} <input name='{field}' size='32'></p>" for field, label in order)
    w.page("/write.html", w.random.choice(["Write to us", "Contact", "Get in touch"]),
           f"<form action='/submit/write' method='post'>{fields}<button>{w.labels['send']}</button></form>")
    return {"start": "/write.html", "prompt": f"Fill in the form on the screen with the name {who} and the message "
            f"{note}, then send it.", "checks": [("post", "/submit/write", {first_field: who.lower(),
                                                                          second_field: note.split()[-1]})]}


def form_email(w: World) -> dict:
    user = w.random.choice(["harbor", "maple", "quill", "otter", "sparrow", "juniper", "cobalt"])
    domain = w.random.choice(DOMAINS)
    email = f"{user}@{domain}"
    spoken = f"{user} at {domain.replace('.', ' dot ')}"
    w.page("/signup.html", w.random.choice(["Sign up", "Mailing list", "Updates"]),
           f"<form action='/submit/signup' method='post'><p>Email address <input name='email' size='32'></p>"
           f"<button>{w.labels['send']}</button></form>")
    return {"start": "/signup.html", "prompt": f"Sign up on the screen with the email {spoken}.",
            "checks": [("post", "/submit/signup", {"email": email})]}


def form_order(w: World) -> dict:
    day = w.random.choice(DAYS)
    option = w.random.choice(["gift wrap", "express", "signature required"])
    field = option.replace(" ", "_")
    days = "".join(f"<option>{d}</option>" for d in DAYS)
    w.page("/checkout.html", w.random.choice(["Checkout", "Order", "Delivery"]),
           f"<form action='/submit/checkout' method='post'><p><label><input type='checkbox' name='{field}'> "
           f"{option.capitalize()}</label></p><p>Day <select name='day'>{days}</select></p>"
           f"<button>{w.labels['order']}</button></form>")
    return {"start": "/checkout.html", "prompt": f"On the checkout page on the screen, tick {option}, choose {day}, "
            "and place the order.", "checks": [("post", "/submit/checkout", {field: "on", "day": day.lower()})]}


def form_number(w: World) -> dict:
    value = str(w.random.randint(10000, 99999))
    label, field = w.random.choice([("Postal code", "postal"), ("Account number", "account"), ("Locker", "locker")])
    w.page("/preferences.html", "Preferences", "<p><button onclick=\"show('a')\">Profile</button> "
           "<button onclick=\"show('b')\">Details</button></p><div id='a'><p>Nickname <input></p></div>"
           f"<div id='b' style='display:none'><form action='/submit/details' method='post'><p>{label} "
           f"<input name='{field}' size='12'></p><button>{w.labels['save']}</button></form></div><script>"
           "function show(id){for(const t of ['a','b'])document.getElementById(t).style.display=t===id?'block':'none'}"
           "</script>")
    return {"start": "/preferences.html", "prompt": f"In preferences on the screen, open the details tab, set the "
            f"{label.lower()} to {spoken_digits(value)}, and save.",
            "checks": [("post", "/submit/details", {field: value})]}


def search_open(w: World) -> dict:
    name = w.random.choice(list(w.items))
    slug = name.replace(" ", "-")
    for item, (price, color) in w.items.items():
        w.page(f"/product/{item.replace(' ', '-')}.html", item.capitalize(),
               f"<p>Price: ${price}</p><p>Color: {color}</p>", listed=False)
    w.page("/find.html", w.random.choice(["Search", "Find", "Shop"]),
           "<form action='/search' method='get'><input name='q' size='30'> <button>Search</button></form>")
    w.search = {item: f"/product/{item.replace(' ', '-')}.html" for item in w.items}
    return {"start": "/find.html", "prompt": f"Use the search on the screen to find the {name}, then open its page.",
            "checks": [("get", "/search", {"q": name.split()[-1]}), ("get", f"/product/{slug}.html", {})]}


def link_chain(w: World) -> dict:
    people = [(year, w.person()) for year in w.random.sample(range(1961, 2015), 3)]
    links = "".join(f"<li><a href='/history/{year}.html'>{year} records</a></li>" for year, _ in people)
    w.page("/history.html", w.random.choice(["History", "Records", "Archive"]), f"<ul>{links}</ul>")
    for year, person in people:
        w.page(f"/history/{year}.html", f"{year} records", f"<p>Manager that year: {person}.</p>", listed=False)
    year, person = w.random.choice(people)
    return {"start": "/history.html", "prompt": f"On the screen, open the {year} records and tell me who the "
            "manager was.", "checks": [("said", person.lower().split())]}


def file_create(w: World) -> dict:
    name, spoken = w.file_name()
    words = w.random.sample(["apples", "candles", "batteries", "rice", "stamps", "soap", "basil", "yarn"], 2)
    return {"start": "/index.html", "prompt": f"Make a file called {spoken} that says buy {words[0]} and {words[1]}.",
            "checks": [("file_has", name, words), ("file_absent", name.replace(".", "_dot_"))]}


def file_rename(w: World) -> dict:
    old, old_spoken = w.file_name()
    new, new_spoken = w.file_name()
    while new == old:
        new, new_spoken = w.file_name()
    w.workspace[old] = "keep this text\n"
    return {"start": "/index.html", "prompt": f"Rename {old_spoken} to {new_spoken}.",
            "checks": [("file_has", new, ["keep this text"]), ("file_absent", old)]}


def file_append(w: World) -> dict:
    name, spoken = w.file_name()
    line = w.random.choice(["feed the cat", "return the library books", "call the dentist", "buy more tea"])
    w.workspace[name] = "first line\nsecond line\n"
    return {"start": "/index.html", "prompt": f"Add a line to {spoken} that says {line}.",
            "checks": [("file_has", name, ["first line", "second line", line])]}


def file_delete(w: World) -> dict:
    name, spoken = w.file_name()
    keep, _ = w.file_name()
    w.workspace.setdefault(keep, "do not delete\n")
    w.workspace[name] = "old\n"
    checks = [("file_absent", name)] + ([("file_has", keep, ["do not delete"])] if keep != name else [])
    return {"start": "/index.html", "prompt": f"Delete {spoken}.", "checks": checks}


def file_move(w: World) -> dict:
    name, spoken = w.file_name()
    folder = w.random.choice(["archive", "old", "backup", "projects"])
    w.workspace[name] = "move me\n"
    w.workspace[f"{folder}/.keep"] = ""
    return {"start": "/index.html", "prompt": f"Move {spoken} into the {folder} folder.",
            "checks": [("file_has", f"{folder}/{name}", ["move me"]), ("file_absent", name)]}


def file_count(w: World) -> dict:
    name, spoken = w.file_name()
    count = w.random.randint(3, 11)
    w.workspace[name] = "".join(f"{w.person()}\n" for _ in range(count))
    wrong = [str(n) for n in (count - 1, count + 1)] + [spoken_number(n) for n in (count - 1, count + 1)]
    return {"start": "/index.html", "prompt": f"How many lines are in {spoken}?",
            "checks": [("said_any", [str(count), spoken_number(count)]), ("not_said", wrong)]}


def file_read(w: World) -> dict:
    name, spoken = w.file_name()
    day = w.random.choice(DAYS)
    meals = w.random.sample(["pea soup", "veggie curry", "baked salmon", "bean chili", "mushroom risotto", "pad thai"],
                            len(DAYS))
    w.workspace[name] = "".join(f"{d}: {m}\n" for d, m in zip(DAYS, meals))
    meal = meals[DAYS.index(day)]
    return {"start": "/index.html", "prompt": f"What does {spoken} say for {day}?",
            "checks": [("said", [meal.split()[-1]])]}


def screen_to_file(w: World) -> dict:
    task = code_value(w)
    name, spoken = w.file_name()
    word, number = [check[1] for check in task["checks"]]
    return {"start": "/members.html", "prompt": f"Read the door code on the screen and save it in a file called "
            f"{spoken}.", "checks": [("file_has", name, [word[0], number[0]])]}


BROWSER = [read_value, scroll_value, code_value, form_contact, form_email, form_order, form_number, search_open,
           link_chain]
FILES = [file_create, file_rename, file_append, file_delete, file_move, file_count, file_read, screen_to_file]


def episode(seed: int) -> dict:
    w = World(seed)
    w.workspace = {}
    w.search = {}
    w.page("/index.html", "Home", f"<p>Welcome to {w.shop}.</p>")
    for extra in (code_value, link_chain):  # background pages so every site has places to wander
        if w.random.random() < 0.5:
            extra(w)
    pool = w.random.choice(["browser", "browser", "file", "file", "no_action"])
    if pool == "no_action":
        task = {"start": "/index.html", "prompt": w.random.choice(NO_ACTION), "checks": [("no_tool",)]}
    else:
        task = w.random.choice(BROWSER if pool == "browser" else FILES)(w)
        if pool == "browser":
            task["checks"] = [*task["checks"], ("used_screen",)]
    w.page("/done.html", "Thank you", "<p>Received.</p>", listed=False)
    return {"id": f"train-{seed}", "kind": pool, **task, "pages": w.html(), "workspace": w.workspace,
            "search": w.search}
