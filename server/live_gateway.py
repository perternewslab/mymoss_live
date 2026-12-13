"""Live WebSocket gateway: MOSS Live 1.1 compatible wire protocol in front of the duplex engine.

Run ``python -m server [--open]``. The service credential and the browser
launcher are generated under ``data/live-gateway``, outside every HTTP root.

The bearer authorizes the operator. The URL ``user`` is a namespace trusted
under that credential, never an authentication mechanism. Each browser bootstrap
gets its own namespace. ``memory_scope=session`` (default) isolates each chat;
``memory_scope=user`` shares the transcript of one user across sessions and
survives restarts. ``session.memory.clear`` or ``session.close`` with
``forget=true`` erases it.

The gateway listens on loopback only. Reach it from another machine through an
SSH tunnel (``deploy/gpu.sh tunnel``); do not expose the port. To open the web
page directly on a phone, switch on the HTTPS entrance instead
(``LIVE_PUBLIC_PORT``, see ``live_public.py``): it serves the page and its
WebSocket to holders of an access code, and none of the operator API.
"""

import argparse
import asyncio
import base64
import hashlib
import hmac
import http.client
import json
import math
import secrets
import socket
import time
import webbrowser
from collections import deque
from contextlib import asynccontextmanager, nullcontext, suppress
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import uvicorn
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import codecs, live_public
from .config import DATA, ROOT, env
from .live_sessions import Invalid, Sessions, Wake, check, error, event, message

HOME = DATA / "live-gateway"
STATIC = ROOT / "web/live-demo"
PORT = 18770
MODELS = ("moss-live-1.1", "moss-live-1.0", "xiaoya-live-2")
MAX_SECONDS = 3600
RECEIPTS = {"playback.completed", "playback.chunk.completed", "playback.stopped"}
APPENDS = {"session.instructions.append", "session.thinking.append", "session.commentary.append"}
LANGUAGES = ("zh", "en", "ja", "ko", "de", "fr", "es", "ru", "it", "pt", "tr", "el", "id", "ms")


def _text(data):
    check(isinstance(data, str) and len(data) <= 12 * 1024 * 1024)
    try:
        frame = json.loads(data)
        check(isinstance(frame, dict) and isinstance(frame.get("action"), str))
        if "event_id" in frame:
            key = frame["event_id"]
            check(isinstance(key, str) and 1 <= len(key.encode()) <= 256, "invalid_event_id")
        # Reject NaN, Infinity and unpaired surrogates before any downstream logging/encoding.
        json.dumps(frame, ensure_ascii=False, allow_nan=False).encode()
        return frame
    except Invalid:
        raise
    except (ValueError, RecursionError):
        raise Invalid() from None


def _number(value, low, high):
    return type(value) in (float, int) and low <= value <= high and math.isfinite(value)


def _receipt(frame):
    """Playback receipts carry only identifiers and a bounded progress value."""
    action = frame["action"]
    keys = {"turn_id", "run_id"} | ({"chunk_id"} if action == "playback.chunk.completed" else set())
    check(all(isinstance(frame.get(k), str) and 1 <= len(frame[k]) <= 256 for k in keys))
    receipt = {k: frame[k] for k in keys | {"action"}}
    if action == "playback.stopped":
        value = frame.get("played_audio_ms", 0)
        check(type(value) in (int, float) and 0 <= value <= 60000 and math.isfinite(value))
        receipt["played_audio_ms"] = value
    return receipt


def _validate_reply(frame):
    response = frame.get("response")
    code = "invalid_response_request"
    check(isinstance(response, dict) and set(response) <= {"speech", "instructions", "interrupt"}, code)
    check(type(response.get("interrupt", False)) is bool, code)
    check(("speech" in response) != ("instructions" in response), code)
    key = "speech" if "speech" in response else "instructions"
    text = response[key]
    check(isinstance(text, str) and text.strip() and len(text) <= (2000 if key == "speech" else 4000), code)
    return {key: text, "event_id": frame.get("event_id")}


class Access:
    """The service secret never reaches the browser. Each WebSocket upgrade consumes a ticket.

    Two ways in. Loopback: a browser on this machine (or behind an SSH tunnel) presents the one-time code
    from the launcher file; API clients present the bearer. The HTTPS entrance, when enabled: a browser
    anywhere presents the access code; it gets the page and a conversation, never the operator API.
    """

    def __init__(self, token, port, launcher, entrance=None):
        self.token = token
        names = [h.strip() for h in env("LIVE_HOSTS", "").split(",") if h.strip()]
        self.hosts = {f"127.0.0.1:{port}", f"localhost:{port}", *names}
        self.host = f"127.0.0.1:{port}"
        self.origin = "http://" + self.host
        self.origins = {"http://" + host for host in self.hosts}
        self.launcher = launcher
        self.entrance = entrance
        self.browsers = {}
        self.tickets = {}
        self.rotate()

    def rotate(self):
        self.code = secrets.token_urlsafe(32)
        if self.launcher:
            link = f"{self.origin}/#{self.code}"
            page = (
                f'<!doctype html><meta charset="utf-8"><meta name="referrer" content="no-referrer">'
                f'<meta http-equiv="refresh" content="0;url={link}"><a href="{link}">打开小芽 Live</a>'
            ).encode()
            self.fingerprint = hashlib.sha256(page).hexdigest()
            self.launcher.write_bytes(page)

    def _through_entrance(self, request):
        server = request.scope.get("server")
        return bool(self.entrance and server and server[1] == self.entrance.port)

    def local(self, request):
        origins = request.headers.getlist("origin")
        return (
            request.client
            and request.client.host == "127.0.0.1"
            and not self._through_entrance(request)  # the front door also connects from loopback
            and len(request.headers.getlist("host")) == 1
            and request.headers["host"] in self.hosts
            and (not origins or (len(origins) == 1 and origins[0] in self.origins))
        )

    def public(self, request):
        """The request came in through the HTTPS entrance, addressed to it by its public name."""
        origins = request.headers.getlist("origin")
        return (
            self._through_entrance(request)
            and len(request.headers.getlist("host")) == 1
            and request.headers["host"] == self.entrance.host
            and (not origins or (len(origins) == 1 and origins[0] == self.entrance.origin))
        )

    def operator(self, request):
        auth = request.headers.getlist("authorization")
        return len(auth) == 1 and hmac.compare_digest(auth[0].encode(), b"Bearer " + self.token.encode())

    def authorize(self, ws):
        public = self.public(ws)
        if not public and not self.local(ws):
            return False, None
        if not public and self.operator(ws):
            return "operator", None
        protocols = ws.scope.get("subprotocols", [])
        if (
            ws.headers.get("origin") in ({self.entrance.origin} if public else self.origins)
            and len(protocols) == 2
            and protocols[0] == "live-v1"
            and protocols[1].startswith("bearer.")
        ):
            ticket = protocols[1][7:]
            expiry, browser = self.tickets.pop(ticket, (0, ""))
            if min(expiry, self.browsers.get(browser, 0)) > time.monotonic():
                return hashlib.sha256(browser.encode()).hexdigest(), "live-v1"
        return False, None

    async def ticket(self, request: Request, voices):
        public = self.public(request)
        if (
            (not public and not self.local(request))
            or request.headers.get("origin") not in ({self.entrance.origin} if public else self.origins)
            or (request.headers.get("x-local-live") != "1")
        ):
            return Response(status_code=403)
        body = bytearray()
        async for part in request.stream():
            body.extend(part)
            if len(body) > 1024:
                return Response(status_code=413)
        try:
            code = json.loads(body or b"{}").get("code", "")
            # Loopback: the launcher's one-time code. Entrance: the standing access code, as typed on a phone.
            given, wanted = (
                (live_public.normalize(code), live_public.normalize(self.entrance.code)) if public else (code, self.code)
            )
            valid_code = bool(given) and hmac.compare_digest(given.encode(), wanted.encode())
        except (ValueError, AttributeError, RecursionError):
            return Response(status_code=400)
        now = time.monotonic()
        browser = request.cookies.get("live_ui")
        lifetime = (30 * 86400) if public else (8 * 3600)
        fresh = valid_code and not (public and self.browsers.get(browser, 0) > now)  # a phone keeps its identity
        if fresh:
            if not public:
                self.rotate()
            browser = secrets.token_urlsafe(32)
            self.browsers[browser] = now + lifetime
            if len(self.browsers) > 8:
                self.browsers.pop(next(iter(self.browsers)))
        if self.browsers.get(browser, 0) <= now:
            return Response(status_code=403)
        ticket = secrets.token_urlsafe(32)
        self.tickets[ticket] = (now + 30, browser)
        if len(self.tickets) > 64:
            self.tickets.pop(next(iter(self.tickets)))
        response = JSONResponse({"ticket": ticket, "expires_in": 30, "voices": voices})
        if fresh:
            response.set_cookie(
                "live_ui", browser, max_age=lifetime, httponly=True, samesite="strict", path="/local/ticket", secure=public
            )
        return response


class Relay:
    """One authoritative event loop per connection between the socket and the engine."""

    def __init__(self, socket, connection, history, sessions, voices, interpretation=None):
        self.ws, self.conn, self.history = socket, connection, history
        self.sessions, self.voices = sessions, voices
        self.interpretation = interpretation
        self.mic = self.tagged = False
        self.started = self.activity = time.monotonic()
        self.paused = None
        self.interacted = False
        self.queued = deque()
        self.runs = {}  # run_id -> client_event_id of replies that have not ended
        self.turn_id = None
        self.forget = False
        self.receipts = deque()
        self.playback = "client"
        self.output = {"volume_db": 0, "speed": 1, "delivery_lead_ms": 0}
        self.audio_out = codecs.Output()
        self.audio_in = codecs.Input()
        self.video = {}
        self.image_item = None
        self.video_codecs = []
        self.enabled = set()
        self.video_started = None
        self.video_elapsed = 0
        self.clock_ms = self.start_ms = self.end_ms = self.pts_ms = 0

    @property
    def busy(self):
        return bool(self.runs) or self.conn.listening or self.conn.speaking

    def configure(self):
        self.conn.configure()

    async def emit(self, action, **data):
        await self.ws.send_json(event(action, **data))

    async def send_events(self, events):
        for frame in events:
            await self.ws.send_json(frame)
        return not any(frame["action"] == "error" for frame in events)

    async def pause(self, reason):
        if self.paused is None:
            self.paused = time.monotonic()
            cfg = self.history.config
            self.conn.set_paused(True, vision=(cfg.wake_policy or Wake()).type == "speech_and_vision")
            await self.emit(
                "session.paused",
                reason=reason,
                idle_timeout_s=cfg.idle_timeout_s or 0,
                wake_policy=(cfg.wake_policy or Wake()).model_dump(),
            )

    async def resume(self, reason):
        self.activity = time.monotonic()
        if reason != "disabled":
            self.interacted = True
        if self.paused is not None:
            duration = int(1000 * (self.activity - self.paused))
            self.paused = None
            self.conn.set_paused(False)
            await self.emit("session.resumed", reason=reason, paused_ms=duration)

    async def update(self, frame):
        changes = frame.get("session")
        try:
            prefs = self.history.config.updated(changes)
            if "tools" in changes:
                self.conn.toolset.register(prefs.tools)
        except Invalid as invalid:
            await self.emit("session.updated", error=invalid.code)
            return
        self.history.config = prefs
        self.configure()
        names = [tool.get("name") for tool in prefs.tools]
        await self.emit(
            "session.updated", error="", tools=names, reply_language=prefs.reply_language or "auto"
        )
        if prefs.wake_policy and prefs.wake_policy.type != "none" and not self.interacted:
            await self.pause("wait_for_speech")
        elif (prefs.wake_policy and prefs.wake_policy.type == "none") or not prefs.idle_timeout_s:
            await self.resume("disabled")

    async def configure_media(self, frame):
        settings = {k: v for k, v in frame.items() if k != "action"}
        error_message = ""
        try:
            check(set(settings) <= {"profile", "output_audio", "input_audio", "playback", "video"})
            check(not self.busy and settings.get("profile", "standard") in ("standard", "low"))
            low = settings.get("profile") == "low"
            outgoing = codecs.Output.parse(settings.get("output_audio", {"format": "opus"} if low else {}))
            incoming = codecs.Input.parse(settings.get("input_audio", {}))
            playback = settings.get("playback", self.playback)
            check(playback in ("client", "server"))
            if "video" in settings:
                check(not self.interpretation and self.tagged and self.history.memory_scope == "session")
                result = await self.conn.media.handle(frame)
                if result and result[0]["action"] == "error":
                    await self.send_events(result)
                    return
                check(result and result[0]["action"] == "media.configured")
                data = result[0]["data"]
                check(not data.get("error") and data.get("video"))
                self.video = data["video"]
                self.video_codecs = data.get("available", {}).get("video_codecs", [])
            self.audio_out, self.audio_in, self.playback = outgoing, incoming, playback
            self.conn.playback = playback
        except Invalid:
            error_message = "unsupported or invalid media configuration"
        standard = self.audio_out.standard and self.playback == "client" and self.audio_in.format == "pcm16"
        await self.emit(
            "media.configured",
            error=error_message,
            profile="standard" if standard else "custom",
            input_audio=self.audio_in.describe(),
            output_audio=self.audio_out.describe(),
            playback=self.playback,
            available=dict(
                output_audio=codecs.Output.available(),
                input_audio=codecs.Input.available(),
                profiles=["low", "standard"],
                video_codecs=self.video_codecs or codecs.video_codecs(),
            ),
            **({} if self.interpretation else {"video": self.video}),
        )

    async def media_state(self, frame):
        action = frame["action"]
        if action == "visual.watch":
            rule = frame.get("condition")
            check(isinstance(rule, str) and len(rule) <= 300)
            self.conn.set_watch(rule.strip())
            await self.emit("visual.watch.updated", enabled=bool(rule.strip()))
            return
        if action == "video.state":
            source = frame.get("source")
            check(source in ("camera", "screen") and type(frame.get("enabled")) is bool)
            check(not frame["enabled"] or self.video.get("stream", {}).get("codec"))
        if not await self.send_events(await self.conn.media.handle(frame)):
            return
        if action == "video.state":
            if frame["enabled"]:
                if not self.enabled:
                    self.video_started = time.monotonic()
                self.enabled.add(source)
            else:
                self.enabled.discard(source)
                if self.video_started is not None and not self.enabled:
                    self.video_elapsed += time.monotonic() - self.video_started
                    self.video_started = None

    def discard_pictures(self):
        if self.image_item:
            self.conn.media.clear_pictures()
        self.image_item = None

    async def item(self, frame):
        action = frame["action"]
        if action == "conversation.item.create":
            payload = frame.get("item")
            if isinstance(payload, dict) and payload.get("type") == "function_call_output":
                await self.send_events(self.conn.toolset.receive(frame))
                return
            key, role, text, images = message(payload)
            self.history.check_edit(key, role)
            check(not images or self.history.memory_scope == "session", "invalid_item")
            if images and not await self.send_events(await self.conn.media.handle(frame)):
                return
            replaced = key in self.history.items
            record = self.history.write(role, text, key=key)
            if images:
                self.image_item = record["id"]
            elif self.image_item and self.image_item == key:
                self.discard_pictures()
            await self.emit(
                "conversation.item.created",
                type="conversation.item.created",
                item={k: record[k] for k in ("id", "role", "type")},
                replaced=replaced,
            )
        else:
            key = frame.get("item_id")
            check(isinstance(key, str) and key in self.history.items, "unknown_item")
            if action == "conversation.item.retrieve":
                await self.emit("conversation.item.retrieved", item=self.history.items[key])
                return
            self.history.items.pop(key)
            if self.image_item == key:
                self.discard_pictures()
            await self.emit("conversation.item.deleted", item_id=key)
        self.history.touch()
        await self.resume("client")

    async def respond(self, frame):
        response = frame.get("response")
        if isinstance(response, dict) and "call_ids" in response:
            check(set(response) == {"call_ids"}, "invalid_response_request")
            await self.resume("client")
            await self.conn.create_response(call_ids=response["call_ids"], event_id=frame.get("event_id"))
            return
        request = _validate_reply(frame)
        if self.busy:
            check(len(self.queued) < 8, "response_queue_full")
            if response.get("interrupt") and not self.conn.listening:
                self.conn.interrupt("application")
                self.queued.appendleft(request)
            else:
                self.queued.append(request)
        else:
            await self.resume("client")
            await self.conn.create_response(**request)

    async def cancel(self, frame):
        key, run = frame.get("event_id"), frame.get("run_id")
        check(not (key and run) and (run is None or isinstance(run, str)))
        if key:
            for request in self.queued:
                if request["event_id"] == key:
                    self.queued.remove(request)
                    await self.emit("response.cancelled", client_event_id=key)
                    return
        check(
            self.runs
            and (run is None or run in self.runs)
            and (key is None or key in self.runs.values()),
            "unknown_response",
        )
        self.conn.interrupt("cancelled")

    async def control(self, frame):
        action = frame["action"]
        if self.interpretation:
            check(
                action in RECEIPTS | {"ping", "mic_state", "media.mode", "media.configure"}, "invalid_request"
            )
        if action == "ping":
            value = frame.get("timestamp", 0)
            check(type(value) in (float, int))
            await self.emit("pong", client_timestamp=value, server_recv_timestamp=int(time.time() * 1000))
        elif action == "mic_state":
            check(type(frame.get("enabled")) is bool)
            self.mic = frame["enabled"]
            if not self.mic:
                self.conn.reset_mic()
        elif action == "session.update":
            await self.update(frame)
        elif action == "change_voice":
            name = frame.get("voice_name")
            check(isinstance(name, str) and name in self.voices.ids(), "unsupported_voice")
            self.conn.set_voice(name)
            self.history.voice = name
            await self.emit("voice_changed", name=name)
        elif action == "session.memory.clear":
            check(self.history.memory_scope == "user", "invalid_memory_scope")
            check(not self.busy and not self.queued and self.conn.events.empty(), "response_busy")
            self.sessions.clear(self.history)
            self.conn.set_voice(self.voices.default)
            self.conn.zone, self.conn.location = None, ""
            self.conn.toolset.register([])
            self.configure()
            await self.resume("disabled")
            await self.emit("session.memory.cleared", memory_scope="user")
        elif action in RECEIPTS:
            if self.playback == "client":
                if self.interpretation and "turn_id" not in frame:
                    frame["turn_id"] = self.turn_id
                await self.conn.send(_receipt(frame))
        elif action == "media.mode":
            check(frame.get("binary_protocol") == "tagged-v1")
            self.tagged = True
        elif action == "media.configure":
            await self.configure_media(frame)
        elif action == "media.output.configure":
            check(len(frame) > 1 and set(frame) <= self.output.keys() | {"action"})
            values = {key: frame.get(key, value) for key, value in self.output.items()}
            check(_number(values["volume_db"], -20, 16) and _number(values["speed"], 0.5, 1.5))
            lead = values["delivery_lead_ms"]
            check(_number(lead, 0, 10000) and (not lead or lead >= 300))
            self.conn.set_output(**values)
            self.output = values
            await self.emit("media.output.configured", **values)
        elif action.startswith(("video.", "visual.")):
            check(self.history.memory_scope == "session", "unsupported_control")
            await self.media_state(frame)
        elif action == "response.create":
            await self.respond(frame)
        elif action == "response.cancel":
            await self.cancel(frame)
        elif action in ("conversation.item.create", "conversation.item.delete", "conversation.item.retrieve"):
            await self.item(frame)
        elif action in APPENDS:
            if self.history.append(frame):  # belongs to a task the application is running
                code = self.conn.delegation_update(frame)
                check(not code, code)
            else:
                self.configure()
            await self.emit(
                action + "ed",
                type=action + "ed",
                client_event_id=frame.get("event_id", ""),
                delegation_id=frame.get("delegation_id"),
            )
        elif action == "session.files.attach":
            agent = self.conn.agent
            check(agent is not None, "files_unavailable")
            ids = frame.get("file_ids")
            check(isinstance(ids, list) and 0 < len(ids) <= 8 and all(isinstance(i, str) for i in ids))
            try:
                files = agent.attach(ids)
            except (ValueError, OSError):
                raise Invalid("files_attach_failed") from None
            await self.emit("session.files.attached", client_event_id=frame.get("event_id", ""), files=files)
        elif action == "session.delegation.submit":
            agent = self.conn.agent
            check(agent is not None, "delegation_unavailable")
            objective = frame.get("objective")
            check(isinstance(objective, str) and objective.strip() and len(objective.encode()) <= 16000)
            task = agent.submit(objective.strip())
            await self.emit(
                "session.delegation.submitted",
                client_event_id=frame.get("event_id", ""),
                delegation_id=task.id if task else None,
                admission="ADMIT" if task else "REJECT",
            )
        elif action == "session.delegation.list":
            check(self.conn.agent is not None, "delegation_unavailable")
            await self.emit("session.delegation.listed", tasks=self.conn.agent.listing())
        elif action == "session.delegation.cancel":
            key = frame.get("delegation_id")
            check(isinstance(key, str), "invalid_delegation_id")
            done = self.conn.agent.cancel(key) if self.conn.agent is not None else self.conn.cancel_delegation(key)
            check(done, "delegation_cancel_failed")
        elif action == "client_context.update":
            context = frame.get("context")
            try:
                if context is None:
                    self.conn.zone, self.conn.location = None, ""
                else:
                    check(isinstance(context, dict) and set(context) <= {"time_zone", "location"})
                    zone = ZoneInfo(context["time_zone"])
                    place = context.get("location")
                    where = ""
                    if place is not None:
                        check(isinstance(place, dict) and set(place) == {"latitude", "longitude"})
                        check(_number(place["latitude"], -90, 90) and _number(place["longitude"], -180, 180))
                        where = f"纬度 {place['latitude']:.4f}，经度 {place['longitude']:.4f}"
                    self.conn.zone, self.conn.location = zone, where
            except (Invalid, KeyError, TypeError, ValueError, ZoneInfoNotFoundError):
                await self.emit(
                    "client_context.updated", accepted=False, error="invalid or unsupported context"
                )
                return
            await self.emit("client_context.updated", accepted=True, error="")
        elif action.startswith("session.tool_task."):
            await self.send_events(self.conn.toolset.receive(frame))
        else:
            raise Invalid("unsupported_control")

    async def binary(self, frame):
        check(frame and (self.tagged or not self.interpretation))
        if self.tagged and frame[0] != 0:
            check(not self.interpretation and frame[0] in (5, 6, 7))
            check(("camera" if frame[0] == 5 else "screen") in self.enabled)
            if self.paused is None or (self.history.config.wake_policy or Wake()).type == "speech_and_vision":
                await self.send_events(await self.conn.media.handle(frame))
            return
        payload = frame[1:] if self.tagged else frame
        try:
            audio = self.audio_in.decode(payload)
        except ValueError:
            raise Invalid() from None
        check(0 < len(audio) <= 64000 and not len(audio) % 2)
        if self.mic:
            self.clock_ms += len(audio) / 32
            check(self.clock_ms <= (time.monotonic() - self.started + 3) * 1000)
            await self.conn.send(audio)

    def schedule_receipt(self, data, duration_ms):
        if self.playback != "server":
            return
        ids = {key: data[key] for key in ("run_id", "turn_id")}
        due = max(time.monotonic(), self.receipts[-1][0] if self.receipts else 0)
        if "chunk_id" in data:
            ids.update(action="playback.chunk.completed", chunk_id=data["chunk_id"])
        else:
            ids["action"] = "playback.completed"
        self.receipts.append((due + duration_ms / 1000, ids))

    async def forward(self, frame):
        check(isinstance(frame, dict))
        action, data = frame["action"], dict(frame.get("data", {}))
        if action == "input.speech.started":
            await self.resume("speech")
            self.start_ms = max(0, round(self.clock_ms) - 400)
            data = {} if not self.interpretation else data
        elif action == "input.speech.stopped":
            self.end_ms = round(self.clock_ms)
            data = {} if not self.interpretation else data
        elif action in ("input.transcript.updated", "input.transcript.done"):
            if self.interpretation:
                data.setdefault("audio_start_ms", self.start_ms)
                if action.endswith(".done"):
                    data.setdefault("audio_end_ms", self.end_ms)
                else:
                    data.setdefault("stable_text", "")
        elif action == "response.created":
            await self.resume("reply")
            self.runs[data["run_id"]] = data.get("client_event_id")
            self.turn_id = data["turn_id"]
            self.pts_ms = self.start_ms
            self.audio_out.begin(data["run_id"])
        elif action == "response.audio.context":
            # The engine queues context and PCM back to back. Nothing else can interleave.
            pcm = await asyncio.wait_for(self.conn.recv(), timeout=3)
            check(isinstance(pcm, bytes) and len(pcm) % 2 == 0)
            duration = len(pcm) / 96
            payload = self.audio_out.encode(data["run_id"], pcm)
            data["duration_ms"] = duration
            if self.interpretation:
                data.setdefault("pts_ms", round(self.pts_ms))
                self.pts_ms += duration
            await self.emit(action, **data)
            await self.ws.send_bytes(payload)
            self.schedule_receipt(data, duration)
            return
        elif action == "response.audio.done":
            tail = self.audio_out.finish(data["run_id"])
            if tail:
                await self.ws.send_bytes(tail)  # trailing MP3 frames carry no context event
            self.schedule_receipt(data, 0)
        elif action == "response.audio.stop":
            self.receipts = deque(r for r in self.receipts if r[1]["run_id"] != data["run_id"])
            self.audio_out.finish(data["run_id"])
        elif action in ("response.interrupted", "response.ended"):
            self.runs.pop(data.get("run_id"), None)
            self.activity = time.monotonic()
        elif action == "media.output.configured":
            self.output.update({k: data[k] for k in self.output if k in data})
            data = dict(self.output)
        if self.interpretation:
            if action in ("input.completed", "response.created"):
                return
            if action.startswith("output.transcript.") or action == "response.audio.started":
                data.setdefault("source_start_ms", self.start_ms)
                data.setdefault("source_end_ms", self.end_ms)
                if action.startswith("output.transcript."):
                    data.setdefault("source_turn", self.turn_id)
        await self.emit(action, **data)

    async def tick(self):
        now = time.monotonic()
        if self.image_item and self.image_item not in self.history.items:
            self.discard_pictures()
        while self.receipts and self.receipts[0][0] <= now:
            await self.conn.send(self.receipts.popleft()[1])
        if self.queued and not self.busy:
            await self.resume("client")
            await self.conn.create_response(**self.queued.popleft())
        idle = self.history.config.idle_timeout_s
        if idle and not self.busy and now - self.activity >= idle:
            await self.pause("idle_timeout")

    async def serve(self):
        self.conn.playback = self.playback
        self.configure()
        if self.history.voice and self.history.voice in self.voices.ids():
            self.conn.set_voice(self.history.voice)
        if self.history.config.tools and not self.interpretation:
            self.conn.toolset.register(self.history.config.tools)
        self.started = self.activity = time.monotonic()
        await self.emit(
            "session_attached",
            session_id=self.history.id,
            memory_scope=self.history.memory_scope,
            delegation=self.history.delegation,
            actual_model_id="xiaoya-live-2",
        )
        upload = asyncio.create_task(self.ws.receive())
        download = asyncio.create_task(self.conn.recv())
        try:
            while True:
                done, _ = await asyncio.wait(
                    {upload, download}, timeout=0.02, return_when=asyncio.FIRST_COMPLETED
                )
                if download in done:
                    await self.forward(download.result())
                    while not self.conn.events.empty():  # drain bursts without waiting for the socket
                        await self.forward(self.conn.events.get_nowait())
                    download = asyncio.create_task(self.conn.recv())
                if time.monotonic() - self.started >= MAX_SECONDS:
                    await self.emit("session.closing", code="time_limit", reason="time_limit", reconnect=True)
                    break
                if upload in done:
                    packet = upload.result()
                    if packet["type"] == "websocket.disconnect":
                        return
                    request = None
                    try:
                        if packet.get("bytes") is not None:
                            await self.binary(packet["bytes"])
                        else:
                            request = _text(packet.get("text"))
                            if request["action"] == "session.close":
                                self.forget = request.get("forget") is True
                                break
                            await self.control(request)
                    except Invalid as exc:
                        await self.ws.send_json(error(exc.code, request.get("event_id") if request else None))
                    upload = asyncio.create_task(self.ws.receive())
                await self.tick()
            end = time.monotonic()
            if self.video_started is not None:
                self.video_elapsed += end - self.video_started
            # No playback waits during close. Flush any final microphone segment before the receipt.
            download.cancel()
            await asyncio.gather(download, return_exceptions=True)
            with suppress(TimeoutError):
                async with asyncio.timeout(4):
                    if not download.cancelled():
                        await self.forward(download.result())
                    await self.conn.finish()
                    while not self.conn.events.empty():
                        await self.forward(await self.conn.recv())
            usage = dict(
                audio_duration_ms=max(0, round((end - self.started - self.video_elapsed) * 1000)),
                video_duration_ms=round(self.video_elapsed * 1000),
                web_search_count=self.conn.usage.get("web_search_count", 0),
            )
            await self.emit(
                "session.closed", session_id=self.history.id, usage=usage, metrics=list(self.conn.metrics)
            )
        finally:
            upload.cancel()
            download.cancel()
            await asyncio.gather(upload, download, return_exceptions=True)


def _query(socket):
    params = socket.query_params
    check(params.get("model") in MODELS and len(params.get("user", "")) <= 256)
    check(len(params) == len(params.multi_items()))
    if socket.url.path.endswith("/interpret"):
        check(set(params) <= {"model", "user", "source", "target", "bidirectional", "voice"})
        source, target = params.get("source", "auto"), params.get("target")
        direction = params.get("bidirectional", "0")
        check(target in LANGUAGES and source != target and (source == "auto" or source in LANGUAGES))
        check(direction in ("0", "1") and (source != "auto" or direction == "0"))
        return source, target, direction == "1", params.get("voice", "")
    check(set(params) <= {"model", "user"})


async def _expire(sessions):
    while True:
        await asyncio.sleep(60)
        sessions.expire()
        sessions.save()


class Voices:
    """Voice catalogue shown to clients. Refreshed from the synthesis worker."""

    def __init__(self, rows, default=None):
        self.registered = int(time.time())
        self.set(rows)
        self.default = default or (self.rows[0]["id"] if self.rows else "")

    def set(self, rows):
        self.rows = [
            {"object": "audio.voice", "created_at": row.get("created_at", self.registered), **row} for row in rows
        ]

    def ids(self):
        return {row["id"] for row in self.rows}


def create_app(
    token, *, port=PORT, launcher=None, engine=None, voices=None, runtime=None, store=None, delegations=None, entrance=None
):
    """`engine(history, interpretation)` is an async context manager yielding the conversation object.

    `entrance` (live_public.Entrance) switches on the HTTPS way in for phones.
    """
    if not isinstance(token, str) or len(token) < 32 or not token.isascii():
        raise ValueError("Invalid local access key")
    if engine is None:
        from .engine.runtime import Runtime

        runtime = runtime or Runtime()
        engine = runtime.open
    catalog = Voices(voices or [])
    access = Access(token, port, launcher, entrance)
    # What the entrance hands out: the page's own files, the ticket exchange and the certificate authority.
    pages = {"/", "/ca.crt"} | ({"/" + f.name for f in STATIC.iterdir() if f.is_file()} if STATIC.is_dir() else set())
    if delegations is None:
        delegations = runtime.delegations() if runtime is not None else {"none"}
    sessions = Sessions(store, delegations)

    @asynccontextmanager
    async def lifespan(app):
        if runtime is not None:
            await runtime.start()
            with suppress(Exception):
                catalog.set(await runtime.voices())
                catalog.default = runtime.default_voice(catalog.ids()) or catalog.default
        job = asyncio.create_task(_expire(sessions))
        try:
            yield
        finally:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
            sessions.save()
            if runtime is not None:
                await runtime.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.voices = catalog
    app.state.sessions = sessions
    asked = {"at": 0.0}

    async def voices_now():
        """The synthesis worker may come up after the gateway: ask again for as long as the catalogue is empty."""
        if catalog.rows or runtime is None or time.monotonic() < asked["at"] + 2:
            return
        asked["at"] = time.monotonic()
        with suppress(Exception):
            catalog.set(await asyncio.wait_for(runtime.voices(), 3))
            catalog.default = runtime.default_voice(catalog.ids()) or catalog.default

    @app.middleware("http")
    async def private(request, call_next):
        if access.public(request):
            path, method = request.url.path, request.method
            if not ((method in ("GET", "HEAD") and path in pages) or (method == "POST" and path == "/local/ticket")):
                return Response(status_code=404)
        elif not access.local(request):
            return Response(status_code=403)
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Frame-Options": "DENY",
                "X-Content-Type-Options": "nosniff",
                "Cross-Origin-Resource-Policy": "same-origin",
            }
        )
        return response

    @app.post("/local/ticket")
    async def ticket(request: Request):
        await voices_now()
        return await access.ticket(request, catalog.rows)

    @app.get("/v1/audio/voices")
    async def list_voices(request: Request):
        if not access.operator(request):
            return Response(status_code=401, headers={"WWW-Authenticate": "Bearer"})
        params = request.query_params
        await voices_now()
        rows = catalog.rows
        try:
            check(set(params) <= {"limit", "offset", "after", "status"})
            check(len(params.multi_items()) == len(params))
            check(params.get("status", "ready") == "ready")
            limit = int(params.get("limit", "20"))
            offset = int(params.get("offset", "0"))
            check(1 <= limit <= 150 and offset >= 0)
            if "after" in params:
                check("offset" not in params)
                offset = [row["id"] for row in rows].index(params["after"]) + 1
        except ValueError:
            return JSONResponse(error("invalid_public_request")["data"], status_code=400)
        data = rows[offset : offset + limit]
        more = offset + len(data) < len(rows)
        return {
            "object": "list",
            "data": data,
            "has_more": more,
            "first_id": data[0]["id"] if data else None,
            "last_id": data[-1]["id"] if data else None,
            "next_cursor": data[-1]["id"] if more else None,
        }

    @app.post("/v1/audio/voices")
    async def register_voice(request: Request):
        """Register a zero-shot voice from 2-30 s of speech: JSON {id, name, language, sample_rate, audio(base64 PCM16 mono)}."""
        if not access.operator(request):
            return Response(status_code=401, headers={"WWW-Authenticate": "Bearer"})
        if runtime is None:
            return JSONResponse(error("unsupported_control")["data"], status_code=501)
        body = bytearray()
        async for part in request.stream():
            body.extend(part)
            if len(body) > 8 * 1024 * 1024:
                return Response(status_code=413)
        try:
            payload = json.loads(body)
            pcm = base64.b64decode(payload["audio"], validate=True)
            voice = await runtime.register_voice(
                str(payload["id"]), str(payload.get("name", "")), str(payload.get("language", "")), pcm,
                int(payload.get("sample_rate", 16000)),
            )
            catalog.set(await runtime.voices())
        except (ValueError, KeyError, TypeError) as exc:
            detail = error("invalid_public_request")["data"]
            detail["error"]["message"] = str(exc)[:200] or detail["error"]["message"]
            return JSONResponse(detail, status_code=400)
        except Exception:
            return JSONResponse(error("unavailable")["data"], status_code=503)
        return JSONResponse({"object": "audio.voice", **voice}, status_code=201)

    @app.post("/v1/files")
    async def upload_file(request: Request):
        """Multipart upload (fields: purpose=user_data, file) of an input for background tasks."""
        if not access.operator(request):
            return Response(status_code=401, headers={"WWW-Authenticate": "Bearer"})
        from .engine.agent import MAX_FILE, Vault

        try:
            form = await request.form(max_files=1, max_part_size=MAX_FILE + 1024)
            upload = form["file"]
            data = await upload.read()
            check(form.get("purpose", "user_data") == "user_data" and 0 < len(data) <= MAX_FILE)
            row = Vault("operator").put(Path(upload.filename or "upload.txt").name, data)
        except Exception:
            return JSONResponse(error("invalid_public_request")["data"], status_code=400)
        public = {k: row[k] for k in ("id", "bytes", "created_at", "purpose")}
        return JSONResponse({"object": "file", "filename": row["name"], **public}, status_code=201)

    @app.get("/v1/files/{file_id}/content")
    async def download_file(file_id: str, request: Request):
        if not access.operator(request):
            return Response(status_code=401, headers={"WWW-Authenticate": "Bearer"})
        from .engine.agent import Vault

        row = Vault("operator").get(file_id)
        if row is None:
            return JSONResponse(error("unknown_item")["data"], status_code=404)
        headers = {"Content-Disposition": "attachment"}
        return Response(Path(row["path"]).read_bytes(), media_type="application/octet-stream", headers=headers)

    @app.get("/v1/health")
    async def health(request: Request):
        if not access.operator(request):
            return Response(status_code=401, headers={"WWW-Authenticate": "Bearer"})
        info = await runtime.health() if runtime is not None else {}
        return {"status": "ok", "active_sessions": sum(s.active for s in sessions.records.values()), **info}

    if launcher:

        @app.get("/local/instance")
        async def instance():
            return Response(access.fingerprint)

    if entrance:

        @app.get("/ca.crt")
        async def authority():
            """The private certificate authority, for phones that must trust it before they allow a WebSocket.

            Served inline under the certificate media type: that is what makes iOS offer to install it.
            """
            return Response(entrance.authority.read_bytes(), media_type="application/x-x509-ca-cert")

    @app.websocket("/v1/realtime")
    @app.websocket("/v1/realtime/interpret")
    async def socket(ws: WebSocket):
        principal, protocol = access.authorize(ws)
        if not principal:
            await ws.close(code=1008)
            return
        await ws.accept(subprotocol=protocol)
        await voices_now()
        history = None
        relay = None
        interpretation = None
        try:
            interpretation = _query(ws)
            data = await asyncio.wait_for(ws.receive(), timeout=10)
            frame = _text(data.get("text"))
            check(frame["action"] == "attach_session")
            if access.public(ws):  # a phone gets a conversation, not a worker that runs code on this host
                wanted = frame.get("delegation") or {}
                check(isinstance(wanted, dict) and wanted.get("type", "none") == "none", "delegation_unavailable")
            history = sessions.attach(
                ws.query_params.get("user", ""), {} if interpretation else frame, principal
            )
            async with engine(history, interpretation) as conn:
                relay = Relay(ws, conn, history, sessions, catalog, interpretation)
                await relay.serve()
        except (WebSocketDisconnect, OSError):
            return
        except Exception as exc:
            # Never expose the bearer, model internals, prompts or frames in logs/errors.
            code = exc.code if isinstance(exc, Invalid) else "unavailable"
            if not isinstance(exc, Invalid):
                print("[gateway] session failed:", type(exc).__name__, flush=True)
            with suppress(OSError, RuntimeError, WebSocketDisconnect):
                await ws.send_json(error(code))
        finally:
            if history:
                sessions.release(history, forget=bool(interpretation or (relay and relay.forget)))
            with suppress(OSError, RuntimeError, WebSocketDisconnect):
                await ws.close()

    if STATIC.is_dir():
        app.mount("/", StaticFiles(directory=STATIC, html=True))
    return app


def _already_running(port, launcher):
    """Verify the existing instance without handing credentials to an unknown listener."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", "/local/instance")
        response = conn.getresponse()
        return response.status == 200 and hmac.compare_digest(
            response.read(65), hashlib.sha256(launcher.read_bytes()).hexdigest().encode()
        )
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument(
        "--open", action="store_true", help="Open the private browser launcher on this device"
    )
    options = parser.parse_args()
    HOME.mkdir(parents=True, exist_ok=True, mode=0o700)
    launcher = HOME / ("open.html" if options.port == PORT else f"open-{options.port}.html")
    # Claim the port before rotating the login code. Repeated launches
    # must never invalidate the gateway already in use.
    with socket.socket() as listener:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(("127.0.0.1", options.port))
        except OSError:
            if not _already_running(options.port, launcher):
                parser.error("The local port is unavailable")
            if options.open:
                webbrowser.open(launcher.as_uri())
            print("Live gateway already running", launcher, flush=True)
            return
        _run(listener, launcher, options)


def _run(listener, launcher, options):
    from .live_sessions import Store

    key = HOME / "token.txt"
    if not key.exists():
        with key.open("x", encoding="ascii") as handle:
            handle.write(secrets.token_urlsafe(48))
        key.chmod(0o600)
    entrance = live_public.configure(HOME, options.port + 1)
    app = create_app(
        key.read_text(encoding="ascii").strip(),
        port=options.port,
        launcher=launcher,
        store=Store(HOME / "memory.json"),
        entrance=entrance,
    )
    if options.open:
        import threading

        threading.Timer(1, webbrowser.open, args=[launcher.as_uri()]).start()
    print("Live gateway", f"http://127.0.0.1:{options.port}/", "launcher", launcher, flush=True)
    common = dict(
        proxy_headers=False,
        access_log=False,
        ws_max_size=12 * 1024 * 1024,
        ws_max_queue=32,
        ws_per_message_deflate=False,
        log_level="warning",
    )
    primary = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=options.port, **common))
    if entrance is None:
        primary.run(sockets=[listener])
        return
    print("Public entrance", entrance.origin + "/", "(access code in data/live-gateway/public.key)", flush=True)
    asyncio.run(_serve_with_entrance(primary, listener, app, entrance, common))


async def _serve_with_entrance(primary, listener, app, entrance, common):
    """The loopback server as before, plus the same application over HTTPS behind the public front door."""
    secure = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=entrance.port,
            ssl_certfile=str(entrance.certificate),
            ssl_keyfile=str(entrance.key),
            lifespan="off",  # the application is started and stopped once, by the loopback server
            timeout_keep_alive=20,
            **common,
        )
    )
    secure.capture_signals = nullcontext  # signals belong to the loopback server; this one follows it
    door = await live_public.FrontDoor(entrance.bind, entrance.port, entrance.origin).start()
    follower = asyncio.create_task(secure.serve())
    try:
        await primary.serve(sockets=[listener])
    finally:
        secure.should_exit = True
        await door.close()
        await follower


if __name__ == "__main__":
    main()
