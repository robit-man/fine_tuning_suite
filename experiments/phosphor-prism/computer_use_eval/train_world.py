"""Randomized training worlds for Prism computer use, disjoint from the frozen Cove Supply eval.

Each episode gets its own shop: name, items, prices, people, codes, rooms, form layouts, button labels and
file names are drawn from a seeded generator, so a trained model can only succeed by reading the screen and
hearing the request, never by remembering an answer. No eval value (Cove Supply, its items, names or codes)
appears in any pool here.
"""

from __future__ import annotations

import random

SHOPS = ["Juniper Hardware", "Lark Street Books", "Pine Ridge Pantry", "Meadow Bike Works", "Ember Tea House",
         "Granite Garden Center", "Willow Music", "Copperfield Pets", "Bluebell Bakery", "North Pier Outfitters",
         "Saffron Kitchenware", "Thistle Craft Supply", "Oakmont Stationery", "Riverbend Camping", "Quarry Lane Tiles"]
ITEMS = ["walnut cutting board", "steel thermos", "wool blanket", "ceramic mug", "canvas tote", "bamboo whisk",
         "leather journal", "glass carafe", "pruning shears", "bike bell", "tea strainer", "garden gloves",
         "desk lamp", "paper lantern", "rain poncho", "camp stove", "flower vase", "pocket knife", "bread tin",
         "wind chime", "picture frame", "cotton towel", "copper pan", "spice rack"]
COLORS = ["navy blue", "forest green", "charcoal gray", "mustard yellow", "brick red", "ivory white", "plum purple",
          "sky blue", "olive green", "coral pink", "slate gray", "burnt orange"]
FIRST = ["Priya", "Tobias", "Noor", "Elena", "Marcus", "Wren", "Hugo", "Amara", "Felix", "Leona", "Jonah", "Sana",
         "Otto", "Maya", "Rafael", "Ines", "Dorian", "Talia", "Kenji", "Odette"]
LAST = ["Lindqvist", "Okoro", "Brennan", "Castillo", "Haverford", "Nakamura", "Petrov", "Achebe", "Moreau",
        "Delgado", "Fairweather", "Kowalski", "Abernathy", "Sorensen", "Whitlock", "Ferreira"]
WORDS = ["MAPLE", "COMET", "BADGER", "TULIP", "QUARTZ", "FALCON", "CEDAR", "RIPPLE", "LANTERN", "SPROUT", "VELVET",
         "GLACIER", "PEBBLE", "THUNDER", "MARBLE", "SAGE"]
ROOMS = ["Room Alder", "Room Birch", "Room Cypress", "Room Elm", "Room Fir", "Room Hazel", "Room Larch",
         "Room Maple", "Room Rowan", "Room Spruce", "Studio A", "Studio B", "Hall Two", "Hall Five"]
DOMAINS = ["mailbox.org", "post.net", "letters.io", "inbox.dev"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
ONES = "zero one two three four five six seven eight nine".split()
TENS = {10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen",
        17: "seventeen", 18: "eighteen", 19: "nineteen"}
DECADES = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}
FILE_WORDS = ["notes", "budget", "recipes", "packing", "contacts", "ideas", "chores", "garden", "reading", "trip",
              "invoice", "plants", "music", "workout", "errands", "birthdays"]
EXTENSIONS = [("txt", "dot t x t"), ("md", "dot m d"), ("csv", "dot c s v"), ("log", "dot log"), ("json", "dot jason")]
STYLE = "font:{size}px {font};max-width:{width}px;margin:{top}px auto;line-height:1.5;background:{bg}"


def spoken_number(value: int) -> str:
    if value < 10:
        return ONES[value]
    if value < 20:
        return TENS[value]
    if value < 100:
        tens, ones = divmod(value, 10)
        return DECADES[tens] + ("" if not ones else "-" + ONES[ones])
    hundreds, rest = divmod(value, 100)
    return ONES[hundreds] + " hundred" + ("" if not rest else " " + spoken_number(rest))


def spoken_digits(text: str) -> str:
    return " ".join(ONES[int(char)] for char in text)


class World:
    """One shop site plus workspace and tasks, from a seed."""

    def __init__(self, seed: int):
        self.random = random.Random(seed)
        r = self.random
        self.shop = r.choice(SHOPS)
        self.items = {name: (r.randint(6, 95), r.choice(COLORS)) for name in r.sample(ITEMS, 5)}
        self.style = STYLE.format(size=r.choice([17, 19, 21]), font=r.choice(["sans-serif", "serif", "monospace"]),
                                  width=r.choice([760, 900, 1040]), top=r.choice([12, 24, 40]),
                                  bg=r.choice(["#ffffff", "#fbf8f1", "#f3f6fb"]))
        self.labels = {"send": r.choice(["Send", "Submit", "Send message", "Go"]),
                       "save": r.choice(["Save", "Apply", "Update", "Save changes"]),
                       "order": r.choice(["Place order", "Order now", "Confirm order", "Buy"])}
        self.pages: dict[str, str] = {}
        self.nav: list[tuple[str, str]] = []

    def person(self) -> str:
        return f"{self.random.choice(FIRST)} {self.random.choice(LAST)}"

    def page(self, path: str, title: str, body: str, *, listed: bool = True) -> None:
        if listed and path not in dict(self.nav):
            self.nav.append((path, title))
        self.pages[path] = (title, body)

    def html(self) -> dict[str, str]:
        links = " | ".join(f"<a href='{path}'>{title}</a>" for path, title in self.nav)
        return {path: (f"<!doctype html><html><head><meta charset='utf-8'><title>{title} - {self.shop}</title></head>"
                       f"<body style='{self.style}'><h1>{title}</h1><nav style='margin-bottom:18px'>{links}</nav>"
                       f"{body}</body></html>") for path, (title, body) in self.pages.items()}

    def file_name(self) -> tuple[str, str]:
        word = self.random.choice(FILE_WORDS)
        extension, spoken = self.random.choice(EXTENSIONS)
        return f"{word}.{extension}", f"{word} {spoken}"
