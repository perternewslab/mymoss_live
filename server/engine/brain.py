"""Chat-model access for the conversation engine.

Three roles share one OpenAI-compatible client:

* ``front``  low-latency voice replies (streamed, tools allowed)
* ``back``   deliberate reasoning for delegated work and tool-heavy research
* ``reflex`` tiny constrained decisions for turn-taking (one short answer)

Each role points at any OpenAI-compatible endpoint: a local llama.cpp server on
the GPU or a hosted API. Connections are kept warm because a fresh TLS handshake
costs more than the model's own time to first token.
"""

import asyncio
import base64
import json
import time
from contextlib import suppress
from dataclasses import dataclass, field

import httpx


class BrainError(RuntimeError):
    pass


@dataclass
class Endpoint:
    name: str
    base_url: str
    model: str
    api_key: str = ""
    extra: dict = field(default_factory=dict)  # provider specific body fields
    images: bool = False
    grammar: bool = False  # llama.cpp style constrained decoding
    timeout: float = 60.0

    @property
    def configured(self):
        return bool(self.base_url and self.model)


@dataclass
class Delta:
    text: str = ""
    reasoning: str = ""
    tool_calls: list | None = None  # complete calls, only on the final delta
    finish: str | None = None
    usage: dict | None = None


class Brain:
    """Chat models by role.

    local   the on-GPU model: fast replies and reflexes
    cloud   the hosted model that answers in real time (its reasoning phase switched off)
    think   the same hosted model with reasoning: a few seconds, while a reply waits
    deep    the hosted reasoning tier: tens of seconds, for background work
    """

    def __init__(self, local=None, cloud=None, deep=None, think=None):
        self.local = local if local and local.configured else None
        self.cloud = cloud if cloud and cloud.configured else None
        self.deep = deep if deep and deep.configured else self.cloud
        self.think = think if think and think.configured else self.deep
        if self.local is None and self.cloud is None:
            raise BrainError("no chat model configured")
        self._clients = {}
        self._warm = None
        self.stats = {"calls": 0, "errors": 0}

    @property
    def endpoints(self):
        return [e for e in (self.local, self.cloud, self.deep) if e is not None]

    def _client(self, endpoint):
        client = self._clients.get(endpoint.base_url)
        if client is None:
            client = httpx.AsyncClient(
                base_url=endpoint.base_url.rstrip("/"),
                trust_env=False,
                timeout=httpx.Timeout(endpoint.timeout, connect=10.0),
                limits=httpx.Limits(max_keepalive_connections=8, keepalive_expiry=300),
            )
            self._clients[endpoint.base_url] = client
        return client

    @staticmethod
    def _headers(endpoint):
        return {"Authorization": "Bearer " + endpoint.api_key} if endpoint.api_key else {}

    async def start(self):
        """Open connections now and keep them alive in the background."""
        self._warm = asyncio.create_task(self._keep_warm())

    async def close(self):
        if self._warm:
            self._warm.cancel()
            await asyncio.gather(self._warm, return_exceptions=True)
        for client in self._clients.values():
            await client.aclose()
        self._clients.clear()

    async def _keep_warm(self):
        seen = {}
        while True:
            for endpoint in self.endpoints:
                if seen.get(endpoint.base_url, 0) < time.monotonic() - 45:
                    seen[endpoint.base_url] = time.monotonic()
                    with suppress(Exception):
                        await self._client(endpoint).get("/models", headers=self._headers(endpoint), timeout=8)
            await asyncio.sleep(15)

    async def stream(self, endpoint, messages, *, tools=None, max_tokens=600, temperature=0.6, **options):
        """Yield Delta objects. Tool calls arrive complete on the last delta."""
        body = {
            "model": endpoint.model,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **endpoint.extra,
            **options,
        }
        if tools:
            body["tools"] = tools
        calls = {}
        finish = usage = None
        self.stats["calls"] += 1
        try:
            async with self._client(endpoint).stream(
                "POST", "/chat/completions", json=body, headers=self._headers(endpoint)
            ) as response:
                if response.status_code != 200:
                    detail = (await response.aread())[:300].decode("utf-8", "replace")
                    raise BrainError(f"{endpoint.name} HTTP {response.status_code}: {detail}")
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    usage = chunk.get("usage") or usage
                    for choice in chunk.get("choices") or ():
                        delta = choice.get("delta") or {}
                        finish = choice.get("finish_reason") or finish
                        for call in delta.get("tool_calls") or ():
                            slot = calls.setdefault(call.get("index", 0), {"id": "", "name": "", "arguments": ""})
                            fn = call.get("function") or {}
                            slot["id"] = call.get("id") or slot["id"]
                            slot["name"] += fn.get("name") or ""
                            slot["arguments"] += fn.get("arguments") or ""
                        text = delta.get("content") or ""
                        reasoning = delta.get("reasoning_content") or ""
                        if text or reasoning:
                            yield Delta(text=text, reasoning=reasoning)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            self.stats["errors"] += 1
            raise BrainError(f"{endpoint.name}: {type(exc).__name__}") from None
        yield Delta(tool_calls=[calls[i] for i in sorted(calls)] or None, finish=finish or "stop", usage=usage)

    async def complete(self, endpoint, messages, *, max_tokens=400, temperature=0.2, timeout=None, **options):
        """One non-streamed completion. Returns the message dict (content, tool_calls)."""
        body = {
            "model": endpoint.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **endpoint.extra,
            **options,
        }
        self.stats["calls"] += 1
        try:
            response = await self._client(endpoint).post(
                "/chat/completions", json=body, headers=self._headers(endpoint), timeout=timeout
            )
            if response.status_code != 200:
                raise BrainError(f"{endpoint.name} HTTP {response.status_code}: {response.text[:300]}")
            return response.json()["choices"][0]["message"]
        except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
            self.stats["errors"] += 1
            raise BrainError(f"{endpoint.name}: {type(exc).__name__}") from None

    async def text(self, endpoint, messages, **options):
        message = await self.complete(endpoint, messages, **options)
        return (message.get("content") or "").strip()

    async def choose(self, messages, labels, *, timeout=0.6, default=None):
        """Pick one label with the local model under a grammar. Returns `default` when it cannot answer in time."""
        endpoint = self.local
        if endpoint is None:
            return default
        options = {"max_tokens": 4, "temperature": 0, "timeout": timeout}
        if endpoint.grammar:
            options["grammar"] = "root ::= " + " | ".join(json.dumps(label) for label in labels)
        try:
            answer = await asyncio.wait_for(self.text(endpoint, messages, **options), timeout + 0.2)
        except (TimeoutError, BrainError):
            return default
        for label in labels:
            if answer.startswith(label):
                return label
        return default

    async def look(self, images, question, labels=("YES", "NO"), timeout=2.5):
        """Yes/no question about still frames, answered by the local vision model."""
        endpoint = self.local if self.local and self.local.images else None
        if endpoint is None or not images:
            return None
        parts = [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")}}
            for jpeg in images
        ]
        parts.append({"type": "text", "text": question})
        options = {"max_tokens": 4, "temperature": 0, "timeout": timeout}
        if endpoint.grammar:
            options["grammar"] = "root ::= " + " | ".join(json.dumps(label) for label in labels)
        try:
            answer = await asyncio.wait_for(self.text(endpoint, [{"role": "user", "content": parts}], **options), timeout + 0.3)
        except (TimeoutError, BrainError):
            return None
        return next((label for label in labels if answer.startswith(label)), None)


def from_settings(config, local_key=""):
    """Endpoints for the configured deployment."""
    local = cloud = deep = think = None
    if config.has_local:
        local = Endpoint("local", config.local_url, config.local_model, local_key, images=True, grammar=True, timeout=30)
    if config.has_cloud:
        fast = {"thinking": {"type": "disabled"}}
        cloud = Endpoint("cloud", config.cloud_url, config.cloud_model, config.cloud_key, extra=fast, images=True)
        deep = Endpoint("deep", config.cloud_url, config.deep_model, config.cloud_key, timeout=180)
        think = Endpoint("think", config.cloud_url, config.cloud_model, config.cloud_key, timeout=60)
    return Brain(local, cloud, deep, think)
