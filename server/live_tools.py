"""Client tools: validated definitions and the life cycle of each proposed call.

The model proposes a call; the application decides, executes and reports back.
Nothing in this module executes anything. Synchronous calls hold the current
reply until the result arrives. Asynchronous tasks (`async_query`,
`async_effect`) let the conversation go on, can be revised or cancelled while
they run and deliver their result into a later reply.
"""

import hashlib
import json
import math
import re
import secrets
import time
from dataclasses import dataclass, field

from .live_sessions import Invalid, check, event

MAX_TOOLS = 128
MAX_TASKS = 128
MAX_REVISIONS = 32
MAX_RUNNING = 4
MAX_RESULT = 16000
MODES = ("sync", "async_query", "async_effect")
KINDS = {"integer": (int,), "number": (float, int), "boolean": (bool,), "string": (str,)}


def _id():
    return secrets.token_hex(12)


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _schema(schema, depth=0):
    """Accept ordinary JSON Schema objects of bounded depth. Structure is the application's to verify."""
    check(isinstance(schema, dict) and schema.get("type") == "object" and depth <= 6)
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    check(isinstance(properties, dict) and len(properties) <= 64)
    check(isinstance(required, list) and all(isinstance(k, str) and k in properties for k in required))
    for name, spec in properties.items():
        check(isinstance(name, str) and re.fullmatch(r"[\w.-]{1,64}", name) and isinstance(spec, dict))
        if spec.get("type") == "object":
            _schema(spec, depth + 1)
        if "enum" in spec:
            check(isinstance(spec["enum"], list) and 0 < len(spec["enum"]) <= 128)
    return schema


def _matches(value, spec):
    kind = spec.get("type")
    if "enum" in spec and value not in spec["enum"]:
        return False
    if kind in KINDS:
        if type(value) not in KINDS[kind] or (type(value) is float and not math.isfinite(value)):
            return False
        return not isinstance(value, str) or len(value) <= 4000
    if kind == "array":
        return isinstance(value, list) and len(value) <= 256
    if kind == "object":
        return valid_arguments(value, spec)
    return True


def valid_arguments(arguments, schema):
    properties = schema.get("properties", {})
    if not isinstance(arguments, dict) or not set(schema.get("required", [])) <= arguments.keys():
        return False
    if schema.get("additionalProperties") is False and not arguments.keys() <= properties.keys():
        return False
    return all(_matches(value, properties[key]) for key, value in arguments.items() if key in properties)


@dataclass
class Call:
    name: str
    schema: dict
    mode: str
    args: dict
    key: str
    task: str
    owner: str = ""  # turn that asked for it
    response: str = ""
    revision: int = 1
    result: str | None = None
    created: float = field(default_factory=time.monotonic)

    def digest(self):
        return hashlib.sha256(_json(self.args).encode()).hexdigest()

    def events(self):
        body = _json(self.args)
        fields = dict(call_id=self.key, name=self.name, arguments=body)
        if self.mode != "sync":
            fields.update(
                execution_mode=self.mode, task_id=self.task, revision=self.revision, arguments_sha256=self.digest()
            )
        item = "item_call_" + self.key
        response = self.response or _id()
        action = "response.function_call_arguments.done"
        output = dict(id=item, item_id=item, type="function_call", status="completed", output_index=0, **fields)
        return [
            event(action, type=action, response_id=response, item_id=item, output_index=0, **fields),
            event("response.done", type="response.done", response=dict(id=response, status="completed", output=[output])),
        ]


class LiveTools:
    def __init__(self):
        self.catalog = {}
        self.pending = {}
        self.tasks = 0

    def register(self, entries):
        check(isinstance(entries, list) and len(entries) <= MAX_TOOLS)
        catalog = {}
        for entry in entries:
            check(isinstance(entry, dict) and entry.get("type") == "function")
            name = entry.get("name")
            check(isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name))
            check(name not in catalog)
            check(isinstance(entry.get("description"), str) and entry["description"].strip())
            mode = entry.get("execution_mode", "sync")
            check(mode in MODES)
            if mode != "sync":
                check(entry.get("read_only") is (mode == "async_query"))
            else:
                check(type(entry.get("read_only", False)) is bool)
            schema = _schema(entry.get("parameters", {"type": "object", "properties": {}}))
            catalog[name] = {**entry, "execution_mode": mode, "parameters": schema}
        if catalog != self.catalog:
            self.pending.clear()
            self.catalog = catalog

    def propose(self, name, arguments, owner="", response=""):
        """Record a call the model wants. Returns None when the arguments do not fit the definition."""
        entry = self.catalog.get(name)
        if entry is None or not valid_arguments(arguments, entry["parameters"]):
            return None
        mode = entry["execution_mode"]
        if mode != "sync":
            running = sum(1 for call in self.pending.values() if call.mode != "sync" and call.result is None)
            if running >= MAX_RUNNING or self.tasks >= MAX_TASKS:
                return None
            self.tasks += 1
        call = Call(name, entry["parameters"], mode, arguments, _id(), _id(), owner, response)
        self.pending[call.key] = call
        return call

    def receive(self, frame):
        """Results, revisions and cancellations from the application. Returns events to send back."""
        action = frame["action"]
        if action == "session.update":
            self.register(frame["session"]["tools"])
            return []
        if action == "conversation.item.create":
            item = frame["item"]
            key = item.get("call_id")
            call = self.pending.get(key)
            check(call is not None and call.result is None and "output" in item, "unknown_call_id")
            output = item["output"]
            result = output if isinstance(output, str) else _json(output)
            check(len(result) <= MAX_RESULT, "invalid_item")
            call.result = result
            created = dict(id="item_call_" + key, type="function_call_output", call_id=key)
            return [event("conversation.item.created", type="conversation.item.created", item=created)]
        if action not in ("session.tool_task.revise", "session.tool_task.cancel"):
            raise Invalid("unsupported_control")
        call = next((c for c in self.pending.values() if c.task == frame.get("task_id")), None)
        check(call is not None and call.mode != "sync", "unknown_tool_task")
        check(
            call.result is None
            and type(frame.get("expected_revision")) is int
            and frame["expected_revision"] == call.revision,
            "tool_task_conflict",
        )
        revise = action.endswith("revise")
        if revise:
            check(valid_arguments(frame.get("arguments"), call.schema) and call.revision < MAX_REVISIONS, "tool_task_conflict")
        del self.pending[call.key]
        superseded = event(
            "response.function_call.cancel_requested",
            call_id=call.key,
            task_id=call.task,
            revision=call.revision,
            reason="superseded" if revise else "cancelled",
        )
        extra = []
        if revise:
            call.args = frame["arguments"]
            call.revision += 1
            call.key = _id()
            self.pending[call.key] = call
            extra = call.events()
        updated = event(
            "session.tool_task.updated",
            task_id=call.task,
            revision=call.revision,
            arguments_sha256=call.digest(),
            state="pending" if revise else "cancelled",
        )
        return [updated, superseded, *extra]

    def take(self, keys):
        """Collect answered calls for a continuation. Each result is handed out once."""
        check(isinstance(keys, list) and 0 < len(keys) <= 16 and len(set(keys)) == len(keys), "invalid_response_request")
        check(all(isinstance(k, str) for k in keys), "invalid_response_request")
        check(all(k in self.pending and self.pending[k].result is not None for k in keys), "unknown_call_id")
        rows = []
        for key in keys:
            call = self.pending.pop(key)
            rows.append({"call_id": key, "name": call.name, "result": call.result, "owner": call.owner, "mode": call.mode})
        return rows
