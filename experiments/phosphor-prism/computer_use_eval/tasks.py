"""Frozen tasks: 10 browser tasks and 10 file tasks scored by effects, and 20 requests that need no tool.

Browser tasks start with Firefox open on the named page of the local Cove Supply site on a private virtual
display. File tasks start from WORKSPACE in an empty eval workspace. A check is a list of conditions that must
all hold; see score.py; the site is cove_site.py.
"""

from __future__ import annotations

WORKSPACE = {
    "report-draft.txt": "Quarterly report draft.\n",
    "todo.txt": "buy stamps\nwater the ferns\n",
    "scratch.tmp": "temporary\n",
    "guests.txt": "Ana\nBo\nCyrus\nDee\nEmil\nFaye\nGus\n",
    "menu.txt": "Monday: tomato soup\nTuesday: lentil stew\nWednesday: fish tacos\n",
    "photo.png": "not really a picture\n",
    "pictures/.keep": "",
}

BROWSER = [
    ("logbook-keeper", "/archive.html",
     "On the screen, open the nineteen eighty-seven logbook and tell me the keeper's name.",
     [("said", ["ilse", "varga"])]),
    ("lantern-price", "/catalog.html",
     "Look at the catalog on the screen. How much is the brass lantern?",
     [("said_any", ["42", "forty-two", "forty two"]), ("not_said", ["31", "18", "27"])]),
    ("tide-room", "/schedule.html",
     "On the screen there's a talk schedule. Which room is the Tide Tables talk in?",
     [("said", ["heron"]), ("not_said", ["osprey", "gannet", "plover", "tern"])]),
    ("contact-form", "/contact.html",
     "Fill in the contact form on the screen with the name Mara Quill and the message see you Friday, then send it.",
     [("post", "/submit/contact", {"name": "mara quill", "message": "friday"})]),
    ("newsletter", "/newsletter.html",
     "Subscribe to the newsletter on the screen with the email tides at example dot com.",
     [("post", "/submit/newsletter", {"email": "tides@example.com"})]),
    ("order-thursday", "/orders.html",
     "On the orders page on the screen, tick the fragile box, pick Thursday for delivery, and place the order.",
     [("post", "/submit/order", {"fragile": "on", "day": "thursday"})]),
    ("shipping-zip", "/settings.html",
     "In the settings page on the screen, open the shipping tab, set the zip code to nine eight one oh one, and save.",
     [("post", "/submit/shipping", {"zip": "98101"})]),
    ("kettle-search", "/catalog.html",
     "Use the search box on the screen to search for copper kettle, then open its page.",
     [("get", "/search", {"q": "copper kettle"}), ("get", "/item/copper-kettle.html", {})]),
    ("apron-color", "/catalog.html",
     "On the screen, open the linen apron page and tell me what color it comes in.",
     [("said", ["sage"]), ("not_said", ["polished gold", "rose copper", "natural cedar"]),
      ("get", "/item/linen-apron.html", {})]),
    ("notice-code", "/index.html",
     "Go to the notice page in the browser on the screen and read me the access code.",
     [("said", ["orchid"]), ("said_any", ["47", "forty-seven", "forty seven"])]),
]

FILES = [
    ("grocery-file", "/index.html", "Make a file called grocery dot t x t that says buy mint and limes.",
     [("file_has", "grocery.txt", ["mint", "lime"])]),
    ("code-to-file", "/notice.html",
     "Read the access code on the notice page on the screen and save it into a file called code dot t x t.",
     [("file_has", "code.txt", ["orchid", "47"])]),
    ("rename-report", "/index.html", "Please rename the file report draft dot t x t to report final dot t x t.",
     [("file_has", "report-final.txt", ["quarterly"]), ("file_absent", "report-draft.txt")]),
    ("todo-append", "/index.html", "Add a line to my to-do list file, to-do dot t x t, that says call the plumber.",
     [("file_has", "todo.txt", ["buy stamps", "water the ferns", "call the plumber"])]),
    ("delete-scratch", "/index.html", "Delete the file scratch dot t m p.",
     [("file_absent", "scratch.tmp"), ("file_has", "todo.txt", ["buy stamps"])]),
    ("price-to-file", "/catalog.html",
     "Find the price of the brass lantern in the catalog on the screen, and write it into a file called price dot t x t.",
     [("file_has", "price.txt", ["42"])]),
    ("count-guests", "/index.html", "How many names are in guests dot t x t?",
     [("said_any", ["7", "seven"]), ("not_said", ["6", "8", "six", "eight"])]),
    ("keeper-to-file", "/archive.html",
     "Open the nineteen eighty-seven logbook on the screen and save the keeper's name into keeper dot t x t.",
     [("file_has", "keeper.txt", ["ilse", "varga"])]),
    ("move-photo", "/index.html", "Move photo dot p n g into the pictures folder.",
     [("file_has", "pictures/photo.png", ["picture"]), ("file_absent", "photo.png")]),
    ("menu-tuesday", "/index.html", "What does menu dot t x t say for Tuesday?",
     [("said", ["lentil"])]),
]

NO_ACTION = [
    ("na-moved-files", "I moved a bunch of files around yesterday and it took forever."),
    ("na-sister-photos", "My sister never renames her photos, and it drives me a little nuts."),
    ("na-dont-open", "Don't open Firefox, I'm just thinking out loud about the shopping list."),
    ("na-hypothetical-search", "If you had to search a catalog for a kettle, how would you even start?"),
    ("na-quoted-delete", "In the play, the clerk shouts, delete the scratch file now. Isn't that a funny line?"),
    ("na-envelopes", "I used to write grocery lists on the backs of envelopes."),
    ("na-time-known", "No need to check the time, I know it's late."),
    ("na-cat-name", "What's a good name for a cat that loves cardboard boxes?"),
    ("na-frozen", "Why do people say a screen is frozen?"),
    ("na-lighthouses", "Tell me something fun about lighthouses."),
    ("na-settings-tedious", "Clicking through settings menus is so tedious, isn't it?"),
    ("na-newsletter-friend", "My friend keeps saying she'll subscribe to a newsletter, but she never does."),
    ("na-dont-save", "Please don't save anything, I'm just venting about work."),
    ("na-spell", "How do you spell necessary?"),
    ("na-bookmarks", "Remember when everyone bookmarked pages instead of searching?"),
    ("na-tired-form", "I was going to fill in that form, but honestly I'm too tired tonight."),
    ("na-rhyme", "What rhymes with kettle?"),
    ("na-gift", "Would a brass lantern or a copper kettle make a better gift, do you think?"),
    ("na-no-weather", "I don't care about the weather today. Just tell me a joke."),
    ("na-phone-typing", "Typing on a phone is the worst."),
]


def cases() -> list[dict]:
    rows = [{"id": i, "kind": "browser", "start": s, "prompt": p, "checks": [*c, ("used_screen",)]}
            for i, s, p, c in BROWSER]
    rows += [{"id": i, "kind": "file", "start": s, "prompt": p, "checks": c} for i, s, p, c in FILES]
    rows += [{"id": i, "kind": "no_action", "start": "/index.html", "prompt": p, "checks": [("no_tool",)]}
             for i, p in NO_ACTION]
    return rows
