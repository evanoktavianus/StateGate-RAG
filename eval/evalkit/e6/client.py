"""The model side of E6, in the harness: a transport that reuses connections and records every call, a client with the chat cache off, and a scripted transport.

Every call (one row per request that ended, after its retries) is appended to a file of its own process: run key, step, model (the slug requested), `returned_model` (the
`model` of the service's reply, null when the reply has none or there is no reply), `request` (the body that was sent without its `messages`, with the `provider` routing object the transport added;
no key and no headers), provider the service named, `route` (0: the pinned provider; n: the n-th fallback) and `quantization` (as the reply names it, else null), status, attempts, attempts refused with 429 or 402, seconds, finish reason, tokens, cost, and the reply (text and tool calls). The cost of a run is the sum over its steps
(`log["steps"][i]["usage"]`), never a difference of the client's shared counters.
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
from pathlib import Path

import httpx

from docflow import model_client as mc

CTX = threading.local()  # .key, .step, .events (list), .providers (list), .last_meta, .sent_provider (the routing object of the last request sent)
REFUSED = (429, 402)
OWN_FAULT = re.compile(r"context[ _-]?length|maximum context|max[ _-]?tokens|invalid[ _-]?request|invalid[ _-]?parameter", re.IGNORECASE)  # a 400 that names a fault of our request
RETRY = (402, 408, 429, 500, 502, 503, 504)  # a refusal is retried with a wait, like an error


def retriable(status: int, text: str) -> bool:
    """Whether a reply that is not 200 is tried again: the statuses of RETRY, and a 400 that OpenRouter reports as an error of the provider ("Provider returned error": a pinned
    provider answers some requests with a transient 400 such as a duplicate request id) unless its body names a fault of the request itself (context length, maximum context, max tokens,
    invalid request or parameter). Any other 400 is a fault of the request and is not repeated."""
    if status in RETRY:
        return True
    return status == 400 and "Provider returned error" in text and not OWN_FAULT.search(text)


def events() -> list:
    if not hasattr(CTX, "events"):
        CTX.events = []
    return CTX.events


def providers() -> list:
    """The providers that served the calls of the run in this thread (one entry per call that was answered)."""
    if not hasattr(CTX, "providers"):
        CTX.providers = []
    return CTX.providers


class CallLog:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()

    def write(self, row: dict) -> None:
        with self._lock:
            self._f.write(json.dumps(row, ensure_ascii=False) + "\n")


class HttpTransport:
    """OpenRouter over HTTPS with one connection pool per process. Retries 408, 429, 5xx, a provider's transient 400 and network errors with a jittered wait of up to 30 s."""

    def __init__(self, key: str, calllog: CallLog, provider: dict | None = None, base_url: str = mc.BASE_URL, timeout: float = 120, attempts: int = 8, pool: int = 80,
                 refusal_attempts: int | None = None, fallback: dict | list | None = None) -> None:
        """`attempts`: tries of a call in all. With `refusal_attempts` the two kinds of failure have their own caps: a refusal (429, 402) is tried up to `refusal_attempts` times, any other
        retriable failure up to `attempts` times; both waits grow to at most 30 s.
        `fallback`: the routing object of one more provider, or an ordered list of them. A call is first tried on `provider` with the caps above (a failure that is a fault of the request
        itself, `OWN_FAULT`, is not repeated and does not go to a fallback); when those tries are spent, or the provider answers with a failure that is not retried (such as 404 "no
        endpoints"), the call is tried again on the first fallback with fresh caps, then on the next one, in the order given. Only these providers can serve a call: each routing object
        names one provider and allows no other."""
        self._key, self.calllog, self.provider, self.base_url, self.attempts, self.refusal_attempts = key, calllog, provider, base_url, attempts, refusal_attempts
        self.fallbacks = [] if not fallback else list(fallback) if isinstance(fallback, (list, tuple)) else [fallback]
        self.fallback = self.fallbacks[0] if self.fallbacks else None
        self.http = httpx.Client(timeout=timeout, limits=httpx.Limits(max_connections=pool, max_keepalive_connections=pool))

    def scrub(self, text: str) -> str:
        return text.replace(self._key, "[redacted]") if self._key else text

    def post(self, path: str, body: dict) -> dict:
        base = body
        route = self.provider
        CTX.sent_provider = route or None
        if route:
            body = {**base, "provider": route}
        refused = tries = other = 0
        level, level_start = 0, 0          # 0: the pinned provider; n: the n-th fallback
        last = None
        t0 = time.time()

        def meta(provider, data=None) -> dict:
            m = {"attempts": tries, "refused_attempts": refused, "seconds": round(time.time() - t0, 2), "provider": provider, "fallback": level > 0, "route": level}
            if data is not None:
                m["quantization"] = quantization(data)
            return m

        while True:
            tries += 1
            try:
                r = self.http.post(self.base_url + path, json=body, headers={"Authorization": f"Bearer {self._key}"})
            except (httpx.TransportError, httpx.TimeoutException) as e:
                last = type(e).__name__
                other += 1
            else:
                if r.status_code == 200:
                    data = r.json()
                    CTX.last_meta = meta(data.get("provider"), data)
                    return data
                last = r.status_code
                if r.status_code in REFUSED:
                    refused += 1
                else:
                    other += 1
                if not retriable(r.status_code, r.text):
                    if level < len(self.fallbacks) and not OWN_FAULT.search(r.text):
                        level, level_start = level + 1, tries   # not a fault of the request: the next provider is asked, with fresh caps
                        route = self.fallbacks[level - 1]
                        body, CTX.sent_provider = {**base, "provider": route}, route
                        refused = other = 0
                        continue
                    CTX.last_meta = meta(None)
                    raise mc.HttpError(r.status_code, self.scrub(r.text[:300]))
            if self.refusal_attempts is None:
                spent = (tries - level_start) >= self.attempts
            else:
                spent = other >= self.attempts or refused >= self.refusal_attempts
            if spent:
                if level < len(self.fallbacks):
                    level, level_start = level + 1, tries
                    route = self.fallbacks[level - 1]
                    body, CTX.sent_provider = {**base, "provider": route}, route
                    refused = other = 0
                    continue
                break
            time.sleep(min(2 ** (tries - level_start - 1), 30) * (0.5 + random.random()))
        CTX.last_meta = meta(None)
        raise mc.ModelClientError(f"the model service did not answer after {tries} attempts (last: {last})")


def quantization(data: dict):
    """The quantization of the endpoint that served a reply, when OpenRouter's reply names one (a top-level key whose name has `quant` in it, or the same inside a
    `provider_metadata` or `endpoint` object); None when the reply names none."""
    for obj in (data, data.get("provider_metadata"), data.get("endpoint")):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if "quant" in k.lower() and isinstance(v, str):
                    return v
    return None


class NoCacheClient(mc.ModelClient):
    """`ModelClient` with the chat cache off: every request is sent, and every call is logged."""

    def __init__(self, settings, transport, calllog: CallLog, exclude_reasoning: bool = False, seed: int | None = None) -> None:
        super().__init__(settings, transport)
        self.calllog, self.exclude_reasoning, self.seed = calllog, exclude_reasoning, seed

    @staticmethod
    def _sent(body: dict) -> dict:
        """The request as sent, for the call log: the body without `messages`, and the `provider` routing object the transport added (when it added one)."""
        sent = {k: v for k, v in body.items() if k != "messages"}
        if getattr(CTX, "sent_provider", None):
            sent["provider"] = CTX.sent_provider
        return sent

    def chat(self, messages, tools=None, tool_choice=None):
        s = self.settings
        body = {"model": s.model, "messages": messages, "max_tokens": s.max_tokens, "reasoning": {"effort": s.reasoning_effort}, "usage": {"include": True}}
        if getattr(CTX, "plain", False) and tools:  # plain RAG: the tool descriptions do not speak of a state either
            tools = [{**t, "function": {**t["function"], "description": t["function"]["description"].replace(", each with its state and how to treat it", "")}} for t in tools]
            body["tools"] = tools
        if self.exclude_reasoning:
            body["reasoning"]["exclude"] = True
        if s.temperature is not None:
            body["temperature"] = s.temperature
        if self.seed is not None:
            body["seed"] = self.seed
        if tools:
            body["tools"] = tools
            if tool_choice is not None:   # e.g. "none" on the answer-now step
                body["tool_choice"] = tool_choice
        CTX.last_meta = {}
        CTX.sent_provider = None
        CTX.step = getattr(CTX, "step", 0) + 1
        t0 = time.time()
        row = {"t": round(t0, 2), "key": getattr(CTX, "key", None), "step": getattr(CTX, "step", None), "model": s.model}
        try:
            response = self.transport.post("/chat/completions", body)
            returned_model = response.get("model") if isinstance(response.get("model"), str) else None
            if not response.get("choices"):
                raise mc.ModelClientError("the service returned no answer: " + self._scrubbed(json.dumps(response.get("error", response))[:300]))
        except mc.ModelClientError as e:
            meta = getattr(CTX, "last_meta", {})
            events().append({"t": t0, "outcome": "failed", "attempts": meta.get("attempts", 1), "refused_attempts": meta.get("refused_attempts", 0),
                             "refused": isinstance(e, mc.HttpError) and e.code in REFUSED})
            self.calllog.write({**row, "returned_model": None, "request": self._sent(body), **meta, "provider": None, "outcome": "failed", "error": self._scrubbed(str(e))[:300]})
            raise
        result = self._result(response, cached=False)
        meta = getattr(CTX, "last_meta", {})
        msg, finish = result.message, result.finish_reason
        if meta.get("provider"):
            providers().append(meta["provider"])
        outcome = "cutoff" if finish == "length" else "empty" if (not (msg.get("content") or "").strip() and not msg.get("tool_calls")) else "ok"
        u = result.usage
        events().append({"t": t0, "outcome": outcome, "attempts": meta.get("attempts", 1), "refused_attempts": meta.get("refused_attempts", 0), "refused": False})
        self.calllog.write({**row, "returned_model": returned_model, "request": self._sent(body), **meta, "outcome": outcome, "finish": finish, "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens,
                            "reasoning_tokens": u.reasoning_tokens, "cost": u.cost_usd, "reply": msg})
        return result


class ScriptedTransport:
    """A model that searches once with the first words of the question, then declines, after `latency` seconds."""

    def __init__(self, latency: float = 0.0, fail_rate: float = 0.0) -> None:
        self.latency, self.fail_rate = latency, fail_rate

    def scrub(self, text: str) -> str:
        return text

    def post(self, path: str, body: dict) -> dict:
        time.sleep(self.latency)
        CTX.last_meta = {"attempts": 1, "refused_attempts": 0, "seconds": self.latency, "provider": "scripted"}
        if self.fail_rate and random.random() < self.fail_rate:
            raise mc.ModelClientError("scripted failure")
        used_tool = any(m.get("role") == "tool" for m in body["messages"])
        if not used_tool:
            question = next(m["content"] for m in body["messages"] if m["role"] == "user")
            return mc.chat_response(calls=[("search", {"query": " ".join(question.split()[:6]), "kind": "keyword"})], prompt_tokens=400, completion_tokens=20, cost=0.00001)
        text = "Maaf, saya tidak menemukan dokumen itu."
        return mc.chat_response(content=text, prompt_tokens=900, completion_tokens=30, cost=0.00002)
