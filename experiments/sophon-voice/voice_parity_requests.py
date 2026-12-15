"""Canonical directed requests for the two arms of the registered voice panel."""

import re

REFERENCE_ROUTES = {
    "synthesis": ("eleven_v4", "http", "https://api.elevenlabs.io/v1/text-to-dialogue"),
    "real_time_speech": ("eleven_v4_turbo", "websocket", "wss://api.elevenlabs.io/v1/text-to-dialogue/stream-input"),
}
OUTPUT_FORMAT = "pcm_24000"
COMPACT_REFERENCE_INPUT = "compact-inline-cues-v1"


def directed_line(case):
    direction = case["direction"]
    if focus := case.get("focus"):
        if case["text"].count(focus) != 1:
            raise ValueError("ambiguous registered target span in a directed line")
        direction += f' The marked words are "{focus}".'
    if pronunciation := case.get("target_pronunciation"):
        direction += f' Use the pronunciation "{pronunciation}".'
    return case["text"], direction


def reference_text(case, *, compact=False):
    text, direction = directed_line(case)
    cues = case.get("reference_cues")
    if compact and cues == {}:
        return text
    if compact and (not isinstance(cues, dict) or any(
            not isinstance(tag, str) or re.fullmatch(r"[a-z][a-z -]{0,31}", tag) is None
            for tag in cues.values())):
        raise ValueError("Register compact delivery tags explicitly for each provider request")
    if cues is None:
        return f"[{direction}] {text}"
    if (not isinstance(cues, dict) or not cues
            or cues.keys() - {"opening", "before_focus", "after_focus"}
            or any(not isinstance(tag, str) or not tag.strip() or re.search(r"[\[\]\r\n]", tag)
                   for tag in cues.values())):
        raise ValueError("Reference cues need valid opening or focus-relative audio tags")
    focus = case.get("focus")
    if cues.keys() & {"before_focus", "after_focus"} and not focus:
        raise ValueError("Focus-relative reference cues require a registered target span")
    if focus:
        start = text.index(focus)
        end = start + len(focus)
        punctuation = re.match(r"[.,!?;:]*", text[end:])
        end += len(punctuation[0])
        if "after_focus" in cues:
            text = f"{text[:end]} [{cues['after_focus']}]{text[end:]}"
        if "before_focus" in cues:
            text = f"{text[:start]}[{cues['before_focus']}] {text[start:]}"
    if "opening" in cues:
        text = f"[{cues['opening']}] {text}"
    return text


def pronunciation_cases(registration, registration_pin, bindings):
    if bindings is None:
        return {}
    if (not isinstance(bindings, dict) or bindings.get("registration_sha256") != registration_pin
            or not isinstance(bindings.get("cases"), dict) or not bindings["cases"]):
        raise ValueError("Pronunciation bindings require a nonempty matching registration")
    cases = bindings["cases"]
    readings = {}
    for key, binding in cases.items():
        case = registration["cases"].get(key, {})
        if not isinstance(binding, dict) or not case.get("focus") or not case.get("target_pronunciation") or any(
                binding.get(field) != case.get(field) for field in ("focus", "target_pronunciation")
        ):
            raise ValueError(f"Pronunciation binding changed the registered focus or reading: {key}")
        locator = binding.get("locator")
        if (not isinstance(locator, dict) or locator.keys() != {"pronunciation_dictionary_id", "version_id"}
                or any(not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value) is None
                       for value in locator.values())):
            raise ValueError(f"Pronunciation dictionary and exact version are required: {key}")
        source = binding.get("dictionary_sha256")
        if not isinstance(source, str) or re.fullmatch(r"[a-f0-9]{64}", source) is None:
            raise ValueError(f"Pin the original pronunciation dictionary contents: {key}")
        version = (locator["pronunciation_dictionary_id"], locator["version_id"])
        for dictionary in (version, source):
            expected = readings.setdefault((dictionary, case["focus"]), case["target_pronunciation"])
            if expected != case["target_pronunciation"]:
                raise ValueError(f"Conflicting readings require distinct pronunciation dictionaries: {key}")
    return cases


def reference_requests(registration, registration_pin, route, *, pronunciation_bindings=None):
    model, transport, endpoint = REFERENCE_ROUTES[route]
    if registration["reference_models"][route] != model:
        raise ValueError("reference capture requires the registered route and model")
    encoding = registration.get("reference_input")
    if encoding is not None and encoding != COMPACT_REFERENCE_INPUT:
        raise ValueError("Unknown provider request encoding")
    if pronunciation_bindings is not None and encoding != COMPACT_REFERENCE_INPUT:
        raise ValueError("Pronunciation dictionaries require the compact reference encoding")
    dictionaries = pronunciation_cases(registration, registration_pin, pronunciation_bindings)
    requests = []
    for key, case in registration["cases"].items():
        request = {"case": key, "text": case["text"],
                   "payload": {"text": reference_text(case, compact=encoding is not None), "model_id": model,
                               "language_code": registration["language"]}}
        if key in dictionaries:
            request["payload"]["pronunciation_dictionary_locators"] = [dictionaries[key]["locator"]]
        elif encoding is not None and case.get("target_pronunciation"):
            request["blocked_reason"] = "Register equivalent explicit pronunciation controls on both routes"
        requests.append(request)
    plan = {"registration_sha256": registration_pin, "route": route, "model_id": model,
            "output_format": OUTPUT_FORMAT, "transport": transport, "endpoint": endpoint, "requests": requests}
    if encoding is not None:
        plan["reference_input"] = encoding
    if dictionaries:
        plan["pronunciation_bindings"] = pronunciation_bindings
    return plan


def phosphor_requests(registration, registration_pin, route):
    if route not in registration["reference_models"]:
        raise ValueError("directed speech capture needs a registered comparison route")
    requests = []
    for key, case in registration["cases"].items():
        text, direction = directed_line(case)
        prompt = f"Read this line aloud with the requested delivery. Speak only the line.\nDelivery: {direction}\nLine: {text}"
        requests.append({"case": key, "text": text,
                         "payload": {"text": text, "direction": direction, "prompt": prompt}})
    return {"schema": "phosphor-directed-parity-requests-v1", "registration_sha256": registration_pin,
            "comparison_route": route, "output_format": OUTPUT_FORMAT, "requests": requests}
