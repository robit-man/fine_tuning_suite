"""Connect Ollama's native structured chat to Sophon's committed turn runtime."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import uuid
from threading import Event
from urllib.parse import urlsplit

from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall

MAX_REPLY_BYTES = 262_144
MAX_IMAGE_BYTES = 4_194_304
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,128}")


def _chat_url(origin: str) -> str:
    url = urlsplit(origin)
    if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1"}
            or url.username is not None or url.password is not None or url.port is None
            or url.path not in {"", "/"} or url.query or url.fragment):
        raise ValueError("Ollama backplane requires an explicit loopback HTTP origin and port")
    return origin.rstrip("/") + "/api/chat"


def _encode_image(image):
    from PIL import Image

    if not isinstance(image, Image.Image) or image.width * image.height > 4_194_304:
        raise ValueError("Ollama native images require a bounded decoded image")
    with io.BytesIO() as stream:
        image.convert("RGB").save(stream, format="PNG")
        data = stream.getvalue()
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("native image exceeds the request limit")
    return base64.b64encode(data).decode("ascii")


def _chat_message(message: dict) -> dict:
    role = message["role"]
    content = message["content"]
    if role not in {"user", "system", "assistant", "tool"}:
        raise ValueError("Ollama backplane received an unsupported message role")
    outgoing = {"role": role, "content": content}
    if isinstance(content, list) and role == "user":
        parts = []
        images = []
        for part in content:
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif part.get("type") == "image" and len(images) < 4:
                images.append(_encode_image(part.get("image")))
            else:
                raise ValueError("Ollama chat accepts text and up to four native image parts")
        outgoing.update(content="\n".join(parts), images=images)
    elif not isinstance(content, str):
        raise ValueError("Ollama chat message content must be text")
    if role == "assistant" and message.get("tool_calls"):
        outgoing["tool_calls"] = [{"id": call["id"], "function": call["function"]} for call in message["tool_calls"]]
    if role == "tool":
        outgoing.update(tool_name=message["name"], tool_call_id=message["tool_call_id"])
    return outgoing


def _decoded_turn(response: dict) -> NativeAssistantTurn:
    if (not isinstance(response, dict) or response.get("done") is not True or response.get("done_reason") != "stop"
            or response.get("error") or response.get("remote_model") or response.get("remote_host")):
        raise RuntimeError("Ollama has not completed a local assistant turn")
    message = response.get("message")
    if (not isinstance(message, dict) or message.get("role") != "assistant"
            or not isinstance(message.get("content"), str)):
        raise ValueError("invalid Ollama assistant message")
    calls = message.get("tool_calls", [])
    if not isinstance(calls, list) or len(calls) > 8:
        raise ValueError("invalid Ollama tool call list")
    parsed, identities = [], set()
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict):
            raise ValueError("invalid Ollama native tool function")
        name, args = function.get("name"), function.get("arguments")
        if not isinstance(name, str) or not _NAME.fullmatch(name) or not isinstance(args, dict):
            raise ValueError("Ollama tool output must contain a valid name and typed arguments")
        identity = call.get("id") or f"call_{uuid.uuid4().hex}"
        if not isinstance(identity, str) or not _NAME.fullmatch(identity) or identity in identities:
            raise ValueError("invalid or duplicate Ollama tool call ID")
        identities.add(identity)
        parsed.append(NativeToolCall(identity, name, args))
    return NativeAssistantTurn(message["content"].strip(), tuple(parsed))


class OllamaChatBackplane:
    """Reuse the selected model's Ollama renderer, tool parser and native vision."""

    def __init__(self, origin: str, model: str, *, context: int = 4096, think: bool = False, timeout_s: float = 120):
        self.url = _chat_url(origin)
        if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:-]{0,199}", model):
            raise ValueError("a local Ollama model tag is required")
        if type(context) is not int or context < 512 or type(think) is not bool or not 0 < timeout_s <= 600:
            raise ValueError("invalid Ollama context, thinking, or timeout settings")
        self.model, self.context, self.think, self.timeout_s = model, context, think, timeout_s

    def complete_turn(
        self, messages, *, media=None, tools=None, audio_index=None, max_new_tokens: int, cancelled: Event,
    ) -> NativeAssistantTurn | None:
        if media is not None or audio_index is not None:
            raise ValueError("the Ollama chat backplane accepts text and native images")
        if cancelled.is_set():
            return None
        if type(max_new_tokens) is not int or not 0 < max_new_tokens < self.context:
            raise ValueError("Ollama generation budget must fit the configured context")
        payload = {
            "model": self.model, "messages": [_chat_message(message) for message in messages],
            "tools": tools or [], "stream": False, "think": self.think,
            "options": {"temperature": 0, "seed": 42, "num_ctx": self.context, "num_predict": max_new_tokens},
        }
        return asyncio.run(self._request(payload, cancelled))

    async def _request(self, payload: dict, cancelled: Event) -> NativeAssistantTurn | None:
        import httpx

        async def receive():
            async with httpx.AsyncClient(trust_env=False, timeout=self.timeout_s) as client:
                async with client.stream("POST", self.url, json=payload) as response:
                    response.raise_for_status()
                    body = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(body) + len(chunk) > MAX_REPLY_BYTES:
                            raise ValueError("Ollama reply exceeds the response limit")
                        body.extend(chunk)
                    reply = json.loads(body)
                    if not isinstance(reply, dict) or reply.get("model") != self.model:
                        raise ValueError("Ollama response model does not match the selected tag")
                    return _decoded_turn(reply)

        async with asyncio.timeout(self.timeout_s):
            task = asyncio.create_task(receive())
            try:
                while not cancelled.is_set():
                    completed, _ = await asyncio.wait({task}, timeout=0.025)
                    if completed:
                        return task.result() if not cancelled.is_set() else None
                return None
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
