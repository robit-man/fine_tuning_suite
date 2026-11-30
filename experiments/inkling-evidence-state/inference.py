"""Record ordinary Ollama completions and keep failed requests in the denominator."""

import json
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class Chat:
    def __init__(self, model, url, tokens, think, timeout):
        self.model = model
        self.url = url.rstrip("/")
        self.tokens = tokens
        self.think = think
        self.timeout = timeout

    def get(self, route):
        with urlopen(self.url + route, timeout=self.timeout) as stream:
            return json.load(stream)

    def digest(self):
        for record in self.get("/api/tags")["models"]:
            if self.model in (record["name"], record.get("model")):
                return record["digest"]
        raise ValueError(f"Ollama model tag is missing: {self.model}")

    def version(self):
        return self.get("/api/version").get("version")

    def ask(self, prompt, guide="", history=(), tools=(), *, include_thinking=False):
        messages = [{"role": "system", "content": guide}] if guide else []
        messages.extend(history)
        messages.append({"role": "user", "content": prompt})
        return self.complete(messages, tools, include_thinking=include_thinking)

    def complete(self, messages, tools=(), *, include_thinking=False, response_format=None):
        data = {"model": self.model, "messages": list(messages), "stream": False,
                "think": self.think, "keep_alive": "4m",
                "options": {"seed": 42, "temperature": 0, "num_ctx": 8192, "num_predict": self.tokens}}
        if tools:
            data["tools"] = tools
        if response_format is not None:
            data["format"] = response_format
        request = Request(self.url + "/api/chat", data=json.dumps(data).encode(),
                          headers={"Content-Type": "application/json",
                                   "X-Ollama-Unify-Workload-Class": "background"})
        started = perf_counter()
        try:
            with urlopen(request, timeout=self.timeout) as response:
                status, body = response.status, json.load(response)
        except HTTPError as error:
            with error:
                status, body = error.code, {"error": error.read(8192).decode(errors="replace")}
        except (URLError, TimeoutError, OSError, ValueError) as error:
            status, body = 0, {"error": str(error)}
        message = body.get("message") or {}
        record = {"content": message.get("content", ""), "calls": message.get("tool_calls", []),
                "http": status, "error": body.get("error"), "done": body.get("done_reason"),
                "wall_ms": round((perf_counter() - started) * 1000, 2),
                "prompt_tokens": body.get("prompt_eval_count"),
                "generated_tokens": body.get("eval_count"), "load_ns": body.get("load_duration"),
                "total_ns": body.get("total_duration")}
        if include_thinking:
            record["thinking"] = message.get("thinking", "") or ""
        return record
