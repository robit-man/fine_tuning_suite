"""Canonical directed requests for the two arms of the registered voice panel."""

REFERENCE_ROUTES = {
    "synthesis": ("eleven_v4", "http", "https://api.elevenlabs.io/v1/text-to-dialogue"),
    "real_time_speech": ("eleven_v4_turbo", "websocket", "wss://api.elevenlabs.io/v1/text-to-dialogue/stream-input"),
}
OUTPUT_FORMAT = "pcm_24000"


def directed_line(case):
    direction = case["direction"]
    if focus := case.get("focus"):
        if case["text"].count(focus) != 1:
            raise ValueError("ambiguous registered target span in a directed line")
        direction += f' The marked words are "{focus}".'
    if pronunciation := case.get("target_pronunciation"):
        direction += f' Use the pronunciation "{pronunciation}".'
    return case["text"], direction


def reference_requests(registration, registration_pin, route):
    model, transport, endpoint = REFERENCE_ROUTES[route]
    if registration["reference_models"][route] != model:
        raise ValueError("reference capture requires the registered route and model")
    requests = []
    for key, case in registration["cases"].items():
        text, direction = directed_line(case)
        requests.append({"case": key, "text": text,
                         "payload": {"text": f"[{direction}] {text}", "model_id": model,
                                     "language_code": registration["language"]}})
    return {"registration_sha256": registration_pin, "route": route, "model_id": model,
            "output_format": OUTPUT_FORMAT, "transport": transport, "endpoint": endpoint, "requests": requests}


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
