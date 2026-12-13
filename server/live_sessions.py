"""Validated session settings and bounded, in-memory history for the local Live gateway."""

import hashlib
import json
import re
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .live import PROMPT


class Invalid(ValueError):
    def __init__(self, code="invalid_public_request"):
        self.code = code
        super().__init__(code)


def check(valid, code="invalid_public_request"):
    if not valid:
        raise Invalid(code)


def event(action, **fields):
    return {"action": action, "data": fields}


def error(code, event_id=None):
    info = {"code": code, "message": "本机服务无法处理该请求。"}
    if event_id:
        info["client_event_id"] = event_id
    return event("error", type="error", error=info)


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Persona(Payload):
    name: str = Field(default="", max_length=128)
    aliases: list[str] = Field(default_factory=list, max_length=16)
    prompt: str = Field(default="", max_length=8000)

    @field_validator("aliases")
    @classmethod
    def short_aliases(cls, value):
        if any(len(alias) > 128 for alias in value):
            raise ValueError("Alias too long")
        return value


class Scenario(Payload):
    preset: Literal["eager", "normal", "cautious"] = "normal"
    description: str = Field(default="", max_length=4000)


class Wake(Payload):
    type: Literal["speech", "none", "speech_and_vision"] = "speech"
    vad_threshold: float = Field(default=0.52, ge=0, le=1)


class Preferences(Payload):
    persona: Persona | None = None
    instructions: str = Field(default="", max_length=16000)
    tools: list[dict] = Field(default_factory=list, max_length=128)
    scenario: Scenario | None = None
    idle_timeout_s: float | None = 0
    wake_policy: Wake | None = None
    reply_language: Literal["zh", "en", "auto", ""] | None = None

    @field_validator("scenario", mode="before")
    @classmethod
    def scenario_text(cls, value):
        return {"description": value} if isinstance(value, str) else value

    @field_validator("idle_timeout_s")
    @classmethod
    def timeout_range(cls, value):
        if value and not 5 <= value <= 60:
            raise ValueError("Invalid timeout")
        return value

    @field_validator("tools")
    @classmethod
    def bound_tools(cls, value):
        if len(json.dumps(value, ensure_ascii=False)) > 65536:
            raise ValueError("Too many tool descriptions")
        return value

    def updated(self, changes):
        check(isinstance(changes, dict))
        try:
            return Preferences.model_validate({**self.model_dump(), **changes})
        except ValidationError as exc:
            raise Invalid(f"invalid {exc.errors()[0]['loc'][0]}") from None

    def prompt(self):
        # Preserve the application's structured card, including its final JSON line.
        if self.instructions.startswith(PROMPT):
            return self.instructions
        persona = self.persona or Persona()
        language = {"en": "只用英文回答。", "zh": "只用中文回答。"}.get(
            self.reply_language, "跟随用户的语言。"
        )
        return "\n".join(
            line
            for line in (
                f"你是{persona.name or '本机语音助手'}。{language}用自然口语简短回答。",
                "别名为" + "、".join(persona.aliases) if persona.aliases else "",
                persona.prompt,
                self.scenario.description if self.scenario else "",
                self.instructions,
            )
            if line
        )


def message(item):
    check(isinstance(item, dict) and item.get("type") == "message", "invalid_item")
    check(set(item) <= {"type", "role", "content", "id"}, "invalid_item")
    check(item.get("role") in ("user", "assistant"), "invalid_item")
    key = item.get("id")
    if key is not None:
        check(isinstance(key, str) and re.fullmatch(r"[\w-]{1,64}", key, re.ASCII), "invalid_item")
    content = item.get("content")
    images = 0
    if isinstance(content, list):
        pieces = []
        for part in content:
            check(isinstance(part, dict), "invalid_item")
            if part.get("type") == "input_image":
                images += 1
            else:
                check(part.get("type") == "input_text" and isinstance(part.get("text"), str), "invalid_item")
                pieces.append(part["text"])
        check(images <= 4 and (not images or item["role"] == "user"), "invalid_item")
        content = "\n".join(pieces)
    check(isinstance(content, str) and (content.strip() or images) and len(content) <= 8000, "invalid_item")
    # Retain message text only. Video frames and image data never survive reconnects.
    return key, item["role"], content, bool(images)


@dataclass
class History:
    user: str
    principal: str = "operator"
    memory_scope: str = "session"
    id: str = field(default_factory=lambda: "session_" + secrets.token_urlsafe(24))
    config: Preferences = field(default_factory=Preferences)
    items: OrderedDict = field(default_factory=OrderedDict)
    updates: OrderedDict = field(default_factory=OrderedDict)
    facts: str = ""
    active: bool = True
    detached: float = 0
    counter: int = 0
    voice: str | None = None

    def check_edit(self, key, role):
        if key in self.items:
            check(self.items[key]["role"] == role, "invalid_item")
        elif key:
            check(not key.startswith("item_"), "invalid_item")

    def write(self, role, text, *, key=None, status="completed"):
        key = key or "item_" + secrets.token_urlsafe(18)
        record = dict(id=key, type="message", role=role, content=text, status=status)
        self.items[key] = record
        if len(self.items) > 64:
            self.items.popitem(last=False)
        return record

    def turns(self):
        turns = []
        for row in self.items.values():
            if row["role"] == "user":
                turns.append({"text": row["content"], "reply": ""})
            elif turns and not turns[-1]["reply"]:
                turns[-1]["reply"] = row["content"]
            else:
                turns.append({"text": "", "reply": row["content"]})
        return turns

    def append(self, frame):
        key, content = frame.get("event_id"), frame.get("content")
        check(frame.get("delegation_id") is None, "invalid_delegation_id")
        check(isinstance(content, str) and content.strip(), "invalid_content")
        check(len(content) <= 2000, "content_too_long")
        check(frame.get("status", "completed") in ("completed", "in_progress", "failed"), "invalid_status")
        digest = hashlib.sha256(json.dumps(frame, sort_keys=True).encode()).digest()
        if key in self.updates:
            check(self.updates[key] == digest, "event_id_conflict")
            return
        if frame["action"] == "session.instructions.append":
            instructions = (self.config.instructions + "\n" + content).strip()
            check(len(instructions) <= 16000, "instructions_full")
            self.config = self.config.updated({"instructions": instructions})
        else:
            self.facts = (self.facts + "\n" + content)[-4000:]
        if key:
            self.updates[key] = digest
            if len(self.updates) > 256:
                self.updates.popitem(last=False)


class Sessions:
    """Session replay requires the same principal, user and options.

    Explicit user scope shares only transcript items across sessions for that
    principal and user. One writer at a time keeps deletion and expiry atomic.
    """

    def __init__(self):
        self.records = {}

    def expire(self):
        cutoff = time.monotonic() - 1800
        for key, session in list(self.records.items()):
            if not session.active and session.detached < cutoff:
                del self.records[key]

    def attach(self, user, frame, principal="operator"):
        self.expire()
        check(set(frame) <= {"action", "session_id", "memory_scope", "delegation"}, "invalid_session_option")
        scope = frame.get("memory_scope", "session")
        check(scope in ("session", "user"), "invalid_memory_scope")
        shared = []
        if scope == "user":
            check(user.strip(), "memory_scope_requires_user")
            shared = [
                s
                for s in self.records.values()
                if s.principal == principal and s.user == user and s.memory_scope == "user"
            ]
            check(not any(s.active for s in shared), "concurrency_limit_exceeded")
        check(frame.get("delegation", {"type": "none"}) == {"type": "none"}, "delegation_unavailable")
        check(sum(s.active for s in self.records.values()) < 3, "concurrency_limit_exceeded")
        key = frame.get("session_id")
        if key is None:
            if len(self.records) >= 32:
                oldest = min((s for s in self.records.values() if not s.active), key=lambda s: s.detached)
                del self.records[oldest.id]
            session = History(user=user, principal=principal, memory_scope=scope)
            if shared:
                session.items = shared[0].items
            self.records[session.id] = session
        else:
            check(isinstance(key, str), "invalid_session_option")
            session = self.records.get(key)
            check(
                session
                and session.user == user
                and session.principal == principal
                and session.memory_scope == scope
                and not session.active,
                "session_option_mismatch",
            )
            session.active = True
        return session

    def clear(self, session):
        session.items.clear()
        session.facts = ""
        session.updates.clear()
        session.config = Preferences()
        session.voice = None
        for key, other in list(self.records.items()):
            if other is not session and other.items is session.items:
                del self.records[key]

    def release(self, session, *, forget=False):
        session.active = False
        session.detached = time.monotonic()
        if forget:
            self.clear(session)
            self.records.pop(session.id, None)
