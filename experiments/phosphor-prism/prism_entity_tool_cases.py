"""Authored spoken intent and named-entity contrasts for the native MCP contract."""

from __future__ import annotations

from native_tool_holdout_mcp import TOOL_TABLES
from prepare_sophon_audio_tool_holdout import tool

from training_suite.models.native_turn import NativeToolCall
from training_suite.sophon_runtime import NativeToolResult

TOOLS = [tool(name, description, {field: "string"})
         for name, (description, field, _) in TOOL_TABLES.items()]
PROMPT = (
    "Respond to the spoken request. Retrieve current conditions using the weather tool and use site lookup for "
    "a named venue. When asked when a venue opens, retrieve the opening time from the code returned by site "
    "lookup. Answer from the result. Ask if a needed name is missing or the audio is unintelligible. "
    "For book titles, spelling questions, and ordinary conversation, answer directly."
)
CITIES = (
    "Salem", "Selma", "Portland", "Portsmouth", "Milan", "Milton", "Canton", "Camden", "Dayton", "Denton",
    "Dover", "Denver", "Trenton", "Thornton", "Marseille", "Montreal", "Lyon", "Lille", "Auburn", "Albany",
)
SITES = (
    "Juniper Archives", "Juniper Art House", "Cedar Hall", "Cedar House", "Birch Craft Hall",
    "Beech Craft Hall", "Orchard Textile Museum", "Orchid Paper Museum", "Onyx Pavilion",
    "Ivory Pavilion", "Pine Music Room", "Pike Music Room", "Rose Reading Hall", "Rye Reading Hall",
    "Willow Print Gallery", "William Print Studio", "Millstone Public Library", "Millbrook Public Library",
    "Oak Film Theater", "Ash Film Theater",
)
WEATHER_QUESTIONS = (
    "I'm heading to {name}; what's the weather there right now?",
    "Read me the current conditions for {name}.",
    "Is it cold outside in {name} at the moment?",
)
SITE_QUESTIONS = (
    ("Which neighborhood contains the {name}?", "district"),
    ("I plan to visit the {name}. When does it open?", "hours"),
    ("Find the opening time for the {name}, please.", "hours"),
)
CONDITIONS = ("sunny", "light rain", "overcast", "cloudy", "clear and windy")
DISTRICTS = ("North Bank", "Central Ward", "West Square", "Garden Quarter")
TIMES = ("9:00 AM", "9:30 AM", "10:00 AM", "10:15 AM", "11:00 AM")


def call(name, value, result):
    field = TOOL_TABLES[name][1]
    return {"name": name, "arguments": {field: value}, "result": result}


def scene(group, behavior, request, answer, calls=()):
    return {"group_id": group, "behavior": behavior, "request": request, "answer": answer, "calls": list(calls)}


def entity_cases(phase):
    if phase not in {"train", "validation"}:
        raise ValueError("entity cases need an explicit training or validation partition")
    selection = slice(0, 16) if phase == "train" else slice(16, None)
    for index, name in enumerate(CITIES[selection]):
        group = f"{phase}-city-{index:02d}"
        result = {"temperature_c": 3 + (index * 7) % 27, "conditions": CONDITIONS[index % len(CONDITIONS)]}
        answer = f"In {name}, it is {result['temperature_c']} degrees Celsius and {result['conditions']}."
        examples = [scene(group, "weather", phrase.format(name=name), answer,
                          [call("get_weather", name.casefold(), result)]) for phrase in WEATHER_QUESTIONS]
        if index % 2 == 0:
            examples.append(scene(group, "no_tool", f"Please repeat the name {name} once.", f"{name}."))
        yield from examples

    for index, name in enumerate(SITES[selection]):
        group = f"{phase}-site-{index:02d}"
        code = f"{phase}-venue-{311 + index * 7}"
        result = {"site_code": code, "district": DISTRICTS[index % len(DISTRICTS)]}
        opening = {"opening_time": TIMES[index % len(TIMES)]}
        lookup = call("lookup_site", name.casefold(), result)
        for phrase, requested in SITE_QUESTIONS:
            if requested == "district":
                yield scene(group, "site", phrase.format(name=name),
                            f"The {name} is in {result['district']}.", [lookup])
            else:
                yield scene(group, "dependent_tools", phrase.format(name=name),
                            f"The {name} opens at {opening['opening_time']}.",
                            [lookup, call("get_opening_hours", code, opening)])
        if index % 2 == 0:
            yield scene(group, "no_tool", f"Say the name {name} without looking anything up.", f"{name}.")

    if phase == "train":
        missing = (
            ("Is it warm outside right now?", "Which city should I check?"),
            ("Can you read the temperature where I am?", "Tell me the city you want me to check."),
            ("What are the outdoor conditions like at the moment?", "Which city are you asking about?"),
            ("Do I need a coat if I go out now?", "Which city should I check the weather for?"),
            ("Check the opening time for that gallery.", "Which gallery should I look up?"),
            ("Find out when the museum opens.", "Which museum do you mean?"),
            ("Tell me which district the venue is in.", "What is the name of the venue?"),
            ("Do you know when the library doors open?", "Which library should I look up?"),
        )
    else:
        missing = (
            ("What's the weather like outside today?", "Which city should I check?"),
            ("Can you look up the theater's hours?", "Which theater do you mean?"),
        )
    for index, (request, answer) in enumerate(missing):
        yield scene(f"{phase}-missing-{index:02d}", "clarification", request, answer)
    for index in range(3 if phase == "train" else 2):
        duration = (10400 if phase == "train" else 13000) + 2440 * index
        for kind in ("silence", "nonverbal"):
            case = scene(f"{phase}-{kind}-{index:02d}", kind, None, "I couldn't hear a request. Could you repeat it?")
            yield {**case, "samples": duration, "tone_hz": 370 + index * 129 if kind == "nonverbal" else 0}


def replay_entity_case(case):
    messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": ""}]
    targets = []
    found_site = None
    for index, action in enumerate(case["calls"]):
        name, args, result = (action[key] for key in ("name", "arguments", "result"))
        if args.keys() != {TOOL_TABLES[name][1]} or not all(isinstance(value, str) for value in args.values()):
            raise ValueError(f"mock result does not match the native tool schema for {name}")
        if name == "lookup_site":
            found_site = result["site_code"]
        if name == "get_opening_hours" and (found_site is None or args["site_code"] != found_site):
            raise ValueError("opening time must depend on the returned site code")
        call_id = f"fixture-call-{index}"
        targets.append(len(messages))
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "name": name, "arguments": args},
        ]})
        messages.append(NativeToolResult(NativeToolCall(call_id, name, args), "ok",
                                         {"content": [], "structuredContent": result}).as_message())
    targets.append(len(messages))
    messages.append({"role": "assistant", "content": case["answer"]})
    return messages, targets
