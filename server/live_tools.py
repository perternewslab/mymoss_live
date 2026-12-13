"""Local tool selection. A call is a proposal to a trusted client, never shell execution."""

import hashlib
import json
import math
import re
import secrets
from dataclasses import dataclass

import httpx

from . import local_brain as brain
from .live_sessions import Invalid, check, event


def _id():
    return secrets.token_hex(12)


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


KINDS = {"integer": (int,), "number": (float, int), "boolean": (bool,), "string": (str,)}


def _field(value, spec):
    return (
        type(value) in KINDS[spec["type"]]
        and ("enum" not in spec or value in spec["enum"])
        and (type(value) is not float or math.isfinite(value))
        and (not isinstance(value, str) or len(value) <= 1500)
    )


def _schema(s):
    check(isinstance(s, dict) and s.get("type") == "object")
    check(set(s) <= {"type", "properties", "required", "additionalProperties", "description"})
    props, required = s.get("properties", {}), s.get("required", [])
    check(isinstance(props, dict) and len(props) <= 16)
    check(isinstance(required, list) and all(isinstance(k, str) and k in props for k in required))
    for name, spec in props.items():
        check(re.fullmatch(r"[\w-]{1,64}", name) and isinstance(spec, dict))
        check(set(spec) <= {"type", "enum", "description"} and spec.get("type") in KINDS)
        if "enum" in spec:
            check(isinstance(spec["enum"], list) and 0 < len(spec["enum"]) <= 64)
            check(all(_field(v, spec) for v in spec["enum"]))
    return {**s, "additionalProperties": False}


def _valid(args, schema):
    props = schema.get("properties", {})
    return (
        isinstance(args, dict)
        and set(schema.get("required", [])) <= args.keys() <= props.keys()
        and all(_field(v, props[k]) for k, v in args.items())
    )


async def _select(catalog, text):
    """Constrained tool name, then separately constrained flat JSON arguments."""
    if not brain._running():
        raise brain.BrainError()
    messages = [
        {
            "role": "system",
            "content": "判断用户是否明确请求使用列出的工具。如果不需要、缺少必需信息或不确定选 none。仅返回工具名称。",
        },
        {"role": "user", "content": brain._clean(_json({"tools": list(catalog.values()), "user": text}))},
    ]
    async with httpx.AsyncClient(trust_env=False, timeout=6) as client:

        async def ask(**options):
            res = await client.post(
                brain.URL,
                headers=brain._headers(),
                json={
                    "model": "family-qwen",
                    "messages": messages,
                    "temperature": 0,
                    "max_tokens": 160,
                    **options,
                },
            )
            res.raise_for_status()
            return res.json()["choices"][0]["message"]["content"].strip()

        name = await ask(grammar="root ::= " + " | ".join(json.dumps(k) for k in ("none", *catalog)))
        if name not in catalog:
            return None
        schema = catalog[name]["parameters"]
        args = {}
        if schema.get("properties"):
            messages.append({"role": "assistant", "content": name})
            messages.append({"role": "user", "content": "只从刚才的请求提取工具参数，以 JSON 对象回答。"})
            args = json.loads(await ask(json_schema=schema))
        return (name, args) if _valid(args, schema) else None


@dataclass
class Call:
    name: str
    schema: dict
    mode: str
    args: dict
    key: str
    task: str
    revision: int = 1
    result: str | None = None

    def events(self):
        body = _json(self.args)
        fields = dict(call_id=self.key, name=self.name, arguments=body)
        if self.mode != "sync":
            fields.update(
                execution_mode=self.mode,
                task_id=self.task,
                revision=self.revision,
                arguments_sha256=hashlib.sha256(body.encode()).hexdigest(),
            )
        item, response = _id(), _id()
        action = "response.function_call_arguments.done"
        return [
            event(action, type=action, response_id=response, item_id=item, output_index=0, **fields),
            event(
                "response.done",
                type="response.done",
                response=dict(
                    id=response, status="completed", output=[dict(id=item, type="function_call", **fields)]
                ),
            ),
        ]


class LiveTools:
    def __init__(self):
        self.catalog = {}
        self.pending = {}

    def register(self, entries):
        check(isinstance(entries, list) and len(entries) <= 32)
        catalog = {}
        for entry in entries:
            check(isinstance(entry, dict) and entry.get("type") == "function")
            name = entry.get("name")
            check(isinstance(name, str) and re.fullmatch(r"[A-Za-z_][\w-]{0,63}", name, re.ASCII))
            check(name not in catalog and name != "none")
            check(isinstance(entry.get("description"), str) and entry["description"].strip())
            mode = entry.get("execution_mode", "sync")
            check(mode in ("sync", "async_query", "async_effect"))
            check(mode == "sync" or entry.get("read_only") is (mode == "async_query"))
            schema = _schema(entry.get("parameters", {"type": "object", "properties": {}}))
            catalog[name] = {**entry, "execution_mode": mode, "parameters": schema}
        if catalog != self.catalog:
            self.pending.clear()
            self.catalog = catalog

    async def choose(self, text):
        catalog = self.catalog
        if not catalog or not text or len(self.pending) >= 16:
            return None
        try:
            proposal = await _select(catalog, text[-2000:])
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, httpx.HTTPError):
            return None
        if not proposal or self.catalog is not catalog:
            return None
        name, args = proposal
        entry = catalog[name]
        call = Call(name, entry["parameters"], entry["execution_mode"], args, _id(), _id())
        self.pending[call.key] = call
        return call

    def receive(self, frame):
        action = frame["action"]
        if action == "session.update":
            self.register(frame["session"]["tools"])
            return []
        if action == "conversation.item.create":
            item = frame["item"]
            key = item.get("call_id")
            call = self.pending.get(key)
            check(call and call.result is None and "output" in item, "unknown_call")
            result = _json(item["output"])
            check(len(result) <= 8000)
            call.result = result
            return [
                event(
                    "conversation.item.created",
                    type="conversation.item.created",
                    item=dict(id=_id(), type="function_call_output", call_id=key),
                )
            ]
        if action not in ("session.tool_task.revise", "session.tool_task.cancel"):
            raise Invalid("unsupported_control")
        call = next((c for c in self.pending.values() if c.task == frame.get("task_id")), None)
        check(
            call
            and call.result is None
            and call.mode != "sync"
            and type(frame.get("expected_revision")) is int
            and frame["expected_revision"] == call.revision,
            "tool_task_conflict",
        )
        revise = action.endswith("revise")
        if revise:
            check(_valid(frame.get("arguments"), call.schema))
        del self.pending[call.key]
        extra = []
        if revise:
            call.args = frame["arguments"]
            call.revision += 1
            call.key = _id()
            self.pending[call.key] = call
            extra = call.events()
        return [
            event(
                "session.tool_task.updated",
                task_id=call.task,
                revision=call.revision,
                arguments_sha256=hashlib.sha256(_json(call.args).encode()).hexdigest(),
                state="pending" if revise else "cancelled",
            ),
            *extra,
        ]

    def take(self, keys):
        check(isinstance(keys, list) and 0 < len(keys) <= 16 and len(set(keys)) == len(keys))
        check(all(k in self.pending and self.pending[k].result is not None for k in keys), "unknown_call")
        results = [{"name": self.pending[k].name, "result": self.pending[k].result} for k in keys]
        check(len(_json(results)) <= 8000)
        for k in keys:
            del self.pending[k]
        return _json(results)
