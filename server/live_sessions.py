"""Validated session settings and bounded conversation history for the Live gateway.

Session-scoped history lives in memory only. User-scoped history (an explicit
choice of the application) is also written to one private JSON file so that it
survives restarts, and is erased on request.
"""

import hashlib
import json
import os
import re
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

MAX_ITEMS = 400
MAX_SESSIONS = 64
DELEGATIONS = {"none"}  # modes this deployment can honour; others are refused, never faked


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
    reply_language: (
        Literal["zh", "en", "ja", "ko", "de", "fr", "es", "ru", "it", "pt", "tr", "el", "id", "ms", "auto", ""] | None
    ) = None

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
    summary: str = ""  # what the assistant remembers of transcript that no longer fits into the prompt
    anchor: str | None = None  # first transcript item currently sent to the models
    active: bool = True
    detached: float = 0
    counter: int = 0
    voice: str | None = None
    dirty: bool = False
    delegation: str = "none"

    def touch(self):
        self.dirty = True

    def check_edit(self, key, role):
        if key in self.items:
            check(self.items[key]["role"] == role, "invalid_item")
        elif key:
            check(not key.startswith("item_"), "invalid_item")

    def write(self, role, text, *, key=None, status="completed"):
        key = key or "item_" + secrets.token_urlsafe(18)
        record = dict(id=key, type="message", role=role, content=text, status=status)
        self.items[key] = record
        if len(self.items) > MAX_ITEMS:
            self.items.popitem(last=False)
        self.dirty = True
        return record

    def append(self, frame):
        key, content = frame.get("event_id"), frame.get("content")
        check(frame.get("delegation_id") is None or self.delegation == "client", "invalid_delegation_id")
        check(isinstance(content, str) and content.strip(), "invalid_content")
        check(len(content) <= 2000, "content_too_long")
        check(frame.get("status", "completed") in ("completed", "in_progress", "failed"), "invalid_status")
        digest = hashlib.sha256(json.dumps(frame, sort_keys=True).encode()).digest()
        if key in self.updates:
            check(self.updates[key] == digest, "event_id_conflict")
            return False
        if frame.get("delegation_id") is not None and frame["action"] != "session.instructions.append":
            if key:
                self.updates[key] = digest
            return True  # the engine routes it to the task it belongs to
        if frame["action"] == "session.instructions.append":
            instructions = (self.config.instructions + "\n" + content).strip()
            check(len(instructions) <= 16000, "instructions_full")
            self.config = self.config.updated({"instructions": instructions})
        else:
            self.facts = (self.facts + "\n" + content).strip()[-4000:]
        self.dirty = True
        if key:
            self.updates[key] = digest
            if len(self.updates) > 256:
                self.updates.popitem(last=False)
        return False


class Store:
    """User-scoped memory on disk: one JSON file, replaced atomically, readable only by the owner."""

    def __init__(self, path):
        self.path = Path(path)

    def load(self):
        try:
            data = json.loads(self.path.read_text("utf-8"))
            return data["users"] if data.get("version") == 1 else []
        except (OSError, ValueError, KeyError, TypeError):
            return []

    def save(self, rows):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        descriptor = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump({"version": 1, "users": rows}, handle, ensure_ascii=False)
        os.replace(temp, self.path)


class Sessions:
    """Session replay requires the same principal, user and options.

    Explicit user scope shares only transcript items across sessions for that
    principal and user. One writer at a time keeps deletion and expiry atomic.
    """

    def __init__(self, store=None, delegations=DELEGATIONS):
        self.records = {}
        self.store = store
        self.delegations = set(delegations)
        for row in store.load() if store else ():
            try:
                session = History(user=row["user"], principal=row["principal"], memory_scope="user", active=False)
                session.items = OrderedDict((item["id"], item) for item in row["items"][-MAX_ITEMS:])
                session.facts = row.get("facts", "")
                session.summary = row.get("summary", "")
                session.detached = time.monotonic()
                session.persisted = True
                self.records[session.id] = session
            except (KeyError, TypeError):
                continue

    def save(self):
        """Write user-scoped transcripts if anything changed since the last save."""
        if not self.store:
            return
        users = [s for s in self.records.values() if s.memory_scope == "user"]
        if not any(s.dirty for s in users) and not getattr(self, "_purged", False):
            return
        rows, seen = [], set()
        # Records of one user share the transcript. The one used last holds the current facts and summary.
        for session in sorted(users, key=lambda s: (s.active, s.detached), reverse=True):
            session.dirty = False
            if id(session.items) in seen:
                continue
            seen.add(id(session.items))
            rows.append(
                dict(
                    principal=session.principal,
                    user=session.user,
                    items=list(session.items.values()),
                    facts=session.facts,
                    summary=session.summary,
                )
            )
        self.store.save(rows)
        self._purged = False

    def expire(self):
        cutoff = time.monotonic() - 1800
        for key, session in list(self.records.items()):
            if not session.active and session.detached < cutoff and not getattr(session, "persisted", False):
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
        delegation = frame.get("delegation") or {"type": "none"}
        check(isinstance(delegation, dict) and delegation.get("type") in self.delegations, "delegation_unavailable")
        check(sum(s.active for s in self.records.values()) < 3, "concurrency_limit_exceeded")
        key = frame.get("session_id")
        if key is None:
            if len(self.records) >= MAX_SESSIONS:
                idle = [s for s in self.records.values() if not s.active and not getattr(s, "persisted", False)]
                if idle:
                    oldest = min(idle, key=lambda s: s.detached)
                    del self.records[oldest.id]
            session = History(user=user, principal=principal, memory_scope=scope)
            session.delegation = delegation["type"]
            if shared:
                latest = max(shared, key=lambda s: s.detached)
                session.items, session.facts = latest.items, latest.facts
                session.summary, session.anchor = latest.summary, latest.anchor
                for older in shared:
                    if older is not latest:  # one earlier call stays resumable, the rest only repeat the transcript
                        del self.records[older.id]
            if scope == "user":
                session.persisted = True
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
        session.facts = session.summary = ""
        session.anchor = None
        session.updates.clear()
        session.config = Preferences()
        session.voice = None
        for key, other in list(self.records.items()):
            if other is not session and other.items is session.items:
                del self.records[key]
        self._purged = True
        self.save()

    def release(self, session, *, forget=False):
        session.active = False
        session.detached = time.monotonic()
        if forget:
            self.clear(session)
            self.records.pop(session.id, None)
            self._purged = True
        self.save()
