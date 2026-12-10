"""Correct step-by-step solutions for randomized training episodes, derived from the finished case.

solution(case) reads only what the case already holds (prompt, checks, generated pages, workspace) and returns a
list of steps, or None for a case it does not cover (no-action requests stay with the model's own passes):

  {"call": name, "args": {...}, "think": text}        one tool call
  {"click_text": text, "then": [step...], "think": t}  find_text on the screen, then click the first match and
                                                       run the extra computer steps (Tab, type, ...) in one call
  {"shell": {...}, "think": text}                      shell in the workspace folder a workspace_file list reported
  {"say": text}                                        the spoken answer that ends the turn

The steps only ever use values the spoken request and the screen or files provide. They are applied to training
worlds alone; the frozen eval (tasks.py) is never solved here.
"""

from __future__ import annotations

import html
import json
import re


def _content(name: str, text: str) -> str:
    """The file tool parses .json content, so a JSON file gets the text as a JSON object."""
    return json.dumps({"text": text.strip()}) + "\n" if name.lower().endswith(".json") else text


def _page(case, path):
    return case["pages"].get(path, "")


def _title(page):
    found = re.search(r"<h1>(.*?)</h1>", page)
    return html.unescape(found.group(1)) if found else ""


def _button(page):
    found = re.search(r"<button>(.*?)</button>", page)
    return html.unescape(found.group(1)) if found else ""


def _spoken_span(prompt, value):
    found = re.search(re.escape(value), prompt, re.IGNORECASE)
    return found.group(0) if found else value


def _quoted(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


def screenshot(think="Let me look at the screen."):
    return {"call": "computer", "args": {"action": "screenshot"}, "think": think}


def filesystem(think="These are workspace files, so I need the file tools."):
    return {"call": "tool_search", "args": {"family": "filesystem"}, "think": think}


def browser(case):
    prompt, start, page = case["prompt"], case["start"], _page(case, case["start"])
    if start == "/stock.html":
        item = re.search(r"(?:cost|color is the) ([a-z ]+?)\?", prompt) or re.search(r"the ([a-z ]+?) cost", prompt)
        name = item.group(1)
        row = re.search(rf"<tr><td>{re.escape(name)}</td><td>\$(\d+)</td><td>(.*?)</td></tr>", page)
        if not row:
            return None
        price, color = row.groups()
        answer = f"The {name} costs ${price}." if "cost" in prompt else f"The {name} is {color}."
        return [screenshot("The answer should be in the table on the screen."), {"say": answer}]
    if start == "/events.html":
        talk = re.search(r"Where is the (.+?) workshop", prompt).group(1)
        room = re.search(rf"<h2>{re.escape(talk)}</h2>.*?<b>Where:</b> (.*?)</p>", page).group(1)
        return [screenshot("I'll find that workshop on the events page."),
                {"call": "computer", "think": "The page is long, so I'll jump to the workshop with find.",
                 "args": {"action": "key", "text": "ctrl+f", "steps": [
                     {"action": "type", "text": talk}, {"action": "key", "text": "Return"},
                     {"action": "key", "text": "Escape"}]}},
                {"say": f"The {talk} workshop is in the {room}."}]
    if prompt.startswith("Open the members page"):
        members = _page(case, "/members.html")
        code = re.search(r"door code is <b>(.*?)</b>", members).group(1)
        return [screenshot("I need the members page; let me see the links."),
                {"click_text": _title(members), "then": [], "think": "That link should be the members page."},
                {"say": f"The door code is {code}."}]
    if start == "/write.html":
        values = {field: value for check in case["checks"] if check[0] == "post" for field, value in check[2].items()}
        labels = re.findall(r"<p>(\w+) <input name='(\w+)'", page)
        message = re.search(r"the message (.+?), then send", prompt).group(1)
        typing = []
        for label, field in labels:
            text = message if label == "Message" else _spoken_span(prompt, values[field])
            typing += [{"action": "key", "text": "Tab"}, {"action": "type", "text": text}]
        steps = [screenshot("I'll see the form first."),
                 {"click_text": labels[0][0], "then": typing,
                  "think": f"Click the {labels[0][0]} label, then Tab into each box in order and type."}]
        steps += [{"click_text": _button(page), "then": [], "think": "Both fields are filled; send it."},
                  {"say": "Done, the form is sent."}]
        return steps
    if start == "/signup.html":
        email = next(check[2]["email"] for check in case["checks"] if check[0] == "post")
        return [screenshot("I'll find the email box."),
                {"click_text": "Email address", "then": [{"action": "key", "text": "Tab"},
                                                         {"action": "type", "text": email}],
                 "think": f"The spoken address is {email}."},
                {"click_text": _button(page), "then": [], "think": "Now submit it."},
                {"say": f"You're signed up with {email}."}]
    if start == "/checkout.html":
        option = re.search(r"tick (.+?), choose", prompt).group(1)
        day = re.search(r"choose (\w+),", prompt).group(1)
        return [screenshot("Let me see the checkout form."),
                {"click_text": option.capitalize(), "then": [], "think": f"Tick {option}."},
                {"click_text": "Day", "then": [{"action": "key", "text": "Tab"}, {"action": "type", "text": day}],
                 "think": f"Choose {day} in the day list."},
                {"call": "computer", "args": {"action": "screenshot"}, "think": "Check the box and the day before ordering."},
                {"click_text": _button(page), "then": [], "think": "Everything is set; place the order."},
                {"say": f"Order placed with {option} for {day}."}]
    if start == "/preferences.html":
        value = next(v for check in case["checks"] if check[0] == "post" for v in check[2].values())
        label = re.search(r"<p>([A-Z][\w ]+?) <input name='\w+' size='12'>", page).group(1)
        return [screenshot("I'll find the details tab."),
                {"click_text": "Details", "then": [], "think": "Open the Details tab."},
                {"click_text": label, "then": [{"action": "key", "text": "Tab"}, {"action": "type", "text": value}],
                 "think": f"Enter {value} as the {label.lower()}."},
                {"click_text": _button(page), "then": [], "think": "Save it."},
                {"say": f"Saved. The {label.lower()} is {value}."}]
    if start == "/find.html":
        name = re.search(r"find the (.+?), then", prompt).group(1)
        return [screenshot("Let me see the search page."),
                {"click_text": "Search", "pick": "last", "offset_x": -120, "then": [{"action": "type", "text": name},
                                                                    {"action": "key", "text": "Return"}],
                 "think": f"Click into the search box left of the button and search for {name}."},
                {"click_text": name, "then": [], "think": "Open its result."},
                {"say": f"The {name} page is open."}]
    if start == "/history.html":
        year = re.search(r"open the (\d+) records", prompt).group(1)
        manager = re.search(r"Manager that year: (.*?)\.</p>", _page(case, f"/history/{year}.html")).group(1)
        return [screenshot("I'll find the year's link."),
                {"click_text": f"{year} records", "then": [], "think": f"Open the {year} records."},
                {"say": f"The manager in {year} was {manager}."}]
    return None


def files(case):
    prompt, workspace = case["prompt"], case["workspace"]
    present = [check[1] for check in case["checks"] if check[0] == "file_has"]
    absent = [check[1] for check in case["checks"] if check[0] == "file_absent"]
    if prompt.startswith("Make a file called"):
        name, words = present[0], next(check[2] for check in case["checks"] if check[0] == "file_has")
        content = f"buy {words[0]} and {words[1]}\n"
        return [filesystem(), {"call": "workspace_file", "args": {"action": "write", "path": name, "content": _content(name, content)},
                               "think": f"The file is {name}."},
                {"say": f"Done, {name} says buy {words[0]} and {words[1]}."}]
    if prompt.startswith("Add a line to"):
        name = present[0]
        line = re.search(r"that says (.+)\.$", prompt).group(1)
        last = workspace[name].rstrip("\n").split("\n")[-1]
        if name.lower().endswith(".json"):  # not valid JSON, so the file tool refuses it; append with the shell
            return [filesystem(), {"call": "workspace_file", "args": {"action": "list", "path": "."},
                                   "think": f"{name} holds plain lines, which the file tool won't write as JSON."},
                    {"call": "tool_search", "args": {"family": "shell"}, "think": "I'll append with the shell."},
                    {"shell": {"command": f"printf '%s\\n' {_quoted(line)} >> {name}", "intent": "mutate_filesystem",
                               "mutation_paths": [name]}, "think": "Append the line in the workspace folder."},
                    {"say": f"Added {line} to {name}."}]
        return [filesystem(), {"call": "workspace_file", "args": {"action": "read", "path": name},
                               "think": f"Read {name} first."},
                {"call": "workspace_file", "think": "Add the new line after the last one.",
                 "args": {"action": "replace", "path": name, "old_text": last, "new_text": f"{last}\n{line}"}},
                {"say": f"Added {line} to {name}."}]
    if prompt.startswith(("How many lines", "What does")):
        name = next(n for n in workspace if prompt.split(" ")[5 if prompt.startswith("How") else 2] in n)
        text = workspace[name]
        if prompt.startswith("How"):
            answer = f"{name} has {len(text.splitlines())} lines."
        else:
            day = re.search(r"say for (\w+)\?", prompt).group(1)
            answer = f"For {day} it says {re.search(rf'{day}: (.*)', text).group(1)}."
        return [filesystem(), {"call": "workspace_file", "args": {"action": "read", "path": name},
                               "think": f"Read {name}."}, {"say": answer}]
    if prompt.startswith("Read the door code"):
        code = re.search(r"door code is <b>(.*?)</b>", _page(case, "/members.html")).group(1)
        return [screenshot("The code should be on the screen."), filesystem("Now save it in the workspace."),
                {"call": "workspace_file", "args": {"action": "write", "path": present[0],
                                                      "content": _content(present[0], f"{code}\n")},
                 "think": f"Write {code} to {present[0]}."},
                {"say": f"Saved {code} to {present[0]}."}]
    if prompt.startswith(("Rename", "Delete", "Move")):
        if prompt.startswith("Delete"):
            command, paths, done = f"rm -- {absent[0]}", [absent[0]], f"Deleted {absent[0]}."
        elif prompt.startswith("Rename"):
            command, paths, done = (f"mv -- {absent[0]} {present[0]}", [absent[0], present[0]],
                                    f"Renamed {absent[0]} to {present[0]}.")
        else:
            command, paths, done = (f"mv -- {absent[0]} {present[0]}", [absent[0], present[0]],
                                    f"Moved {absent[0]} into {present[0].split('/')[0]}.")
        return [filesystem(), {"call": "workspace_file", "args": {"action": "list", "path": "."},
                               "think": "List the workspace to confirm the file and its folder."},
                {"call": "tool_search", "args": {"family": "shell"},
                 "think": "The file tools can't delete or move files, so I need the shell."},
                {"shell": {"command": command, "intent": "mutate_filesystem", "mutation_paths": paths},
                 "think": "Run it in the workspace folder."},
                {"say": done}]
    return None


def solution(case: dict) -> list[dict] | None:
    try:
        if case["kind"] == "browser":
            return browser(case)
        if case["kind"] == "file":
            return files(case)
    except (AttributeError, KeyError, StopIteration, IndexError):
        return None
    return None
