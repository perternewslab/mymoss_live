"""MOSS Live voice-only transport. Credentials, audio and transcripts stay out of logs."""

import asyncio
import json
import logging
import os
import re
from contextlib import asynccontextmanager, suppress

from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus, WebSocketException

from .config import ROOT

URL = "wss://api.mosi.cn/v1/realtime?model=moss-live-1.1"
KEY_FILE = ROOT / "ai_keys" / "moss_api.txt"
# The websockets wire logger would otherwise expose the bearer header and private frames at DEBUG.
_WIRE = logging.Logger("family.moss.wire", level=logging.CRITICAL + 1)

_ERRORS = {
    "not_configured": "请家长检查 MOSS API 密钥配置。",
    "authentication_error": "MOSS API 密钥未通过验证，请家长检查密钥。",
    "permission_error": "请家长核对 MOSS 密钥和实时对话权限。",
    "insufficient_credits": "MOSS 账户余额不足，请家长检查账户。",
    "billing_error": "MOSS 账户暂时无法计费，请家长检查账户。",
    "concurrency_limit_exceeded": "MOSS 实时对话并发已达上限，请稍后重试或改用逐轮讲解。",
    "rate_limit_exceeded": "MOSS 服务繁忙，请稍后重试或改用逐轮讲解。",
    "configuration_error": "未能设置 AI 同学，请稍后重试。",
    "timeout": "连接 MOSS 超时，请稍后重试或改用逐轮讲解。",
    "unavailable": "MOSS 实时对话暂时不可用，可以改用逐轮讲解。",
}


class MossError(Exception):
    def __init__(self, code="unavailable"):
        self.code = code if isinstance(code, str) and code in _ERRORS else "unavailable"
        super().__init__(_ERRORS[self.code])


class _DirectConnect(connect):
    def process_redirect(self, exc):
        # Do not follow even a secure redirect with the API key.
        return exc


def _key():
    raw = os.getenv("MOSS_API_KEY")
    if raw is None:
        try:
            raw = KEY_FILE.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            raise MossError("not_configured") from None
    value = re.sub(r"^(?:key|api|api_key|moss_api_key)\s*[:=]\s*", "", raw.strip(), flags=re.I)
    if not re.fullmatch(r"[!-~]{1,512}", value):
        raise MossError("not_configured")
    return value


def configured():
    try:
        _key()
        return True
    except MossError:
        return False


def _handshake_error(response):
    # Never display a provider message or headers. Several distinct failures use 429.
    with suppress(ValueError, TypeError, AttributeError, RecursionError):
        code = json.loads(response.body).get("error", {}).get("code")
        if isinstance(code, str) and code in _ERRORS:
            return MossError(code)
    return MossError(
        {
            401: "authentication_error",
            402: "billing_error",
            403: "permission_error",
            429: "rate_limit_exceeded",
        }.get(response.status_code)
    )


class _Transcript:
    """Input turns and assistant runs can finish in a different order from when they began."""

    def __init__(self):
        self.inputs = {}
        self.owners = {}
        self.outputs = {}
        self.stopped = set()
        self.current = self.run = None

    def update(self, action, data):
        turn, run, text = data.get("turn"), data.get("run_id"), data.get("text")
        if not isinstance(turn, str):
            turn = None
        if not isinstance(run, str):
            run = None
        if action.startswith("input.transcript.") and isinstance(text, str):
            if action == "input.transcript.revised":
                if turn in self.inputs:
                    self.inputs[turn] = text
                return
            key = turn or self.current or object()
            self.inputs[key] = text
            self.current = None if action.endswith(".done") else key
        elif action == "input.completed" and run:
            self.owners[run] = turn if turn in self.inputs else next(reversed(self.inputs), turn)
        elif action in ("response.created", "response.audio.started"):
            self.run = run
            if run and data.get("kind") != "backchannel" and self.inputs:
                self.owners.setdefault(run, next(reversed(self.inputs)))
        elif action.startswith("output.transcript.") or action == "response.interrupted":
            run = run or self.run
            if run and run not in self.stopped:
                # On interruption only the prefix the child heard belongs to the exchange.
                self.outputs[run] = text if isinstance(text, str) else ""
                if action == "response.interrupted":
                    self.stopped.add(run)
        elif action == "response.ended" and run and data.get("status") in ("aborted", "failed"):
            self.stopped.add(run)
            self.outputs.pop(run, None)

    def turns(self):
        replies = {}
        for run, turn in self.owners.items():
            if reply := self.outputs.get(run, "").strip():
                replies.setdefault(turn, []).append(reply)
        return [
            {"text": text.strip(), "reply": " ".join(replies.get(turn, []))}
            for turn, text in self.inputs.items()
            if text.strip()
        ]


class MossConnection:
    def __init__(self, socket):
        self.socket = socket
        self.transcript = _Transcript()
        self.usage = {}
        self.closing = self.closed = False

    @property
    def turns(self):
        return self.transcript.turns()

    async def send(self, frame):
        try:
            await self.socket.send(
                frame if isinstance(frame, bytes) else json.dumps(frame, ensure_ascii=False)
            )
        except (WebSocketException, OSError, UnicodeError):
            raise MossError() from None

    async def recv(self):
        try:
            raw = await self.socket.recv()
            if isinstance(raw, bytes):
                return raw
            frame = json.loads(raw)
        except (WebSocketException, OSError, ValueError, RecursionError):
            raise MossError() from None
        if not isinstance(frame, dict) or not isinstance(frame.get("action"), str):
            raise MossError()
        action, data = frame["action"], frame.get("data", {})
        if not isinstance(data, dict):
            raise MossError()
        if action == "error":
            error = data.get("error")
            raise MossError(error.get("code") if isinstance(error, dict) else None)
        if action == "session.updated" and data.get("error"):
            raise MossError("configuration_error")
        if action == "session.closing":
            self.closing = True
        if action == "session.closed":
            self.closed = True
            usage = data.get("usage")
            if isinstance(usage, dict):
                for field in ("audio_duration_ms", "video_duration_ms", "web_search_count"):
                    if type(usage.get(field)) is int and usage[field] >= 0:
                        self.usage[field] = usage[field]
        self.transcript.update(action, data)
        return frame

    async def _wait(self, action):
        while not self.closing and not self.closed:
            msg = await self.recv()
            if isinstance(msg, dict) and msg["action"] == action:
                return msg.get("data", {})
        raise MossError()

    async def attach(self, prompt):
        await self.send(
            {
                "action": "attach_session",
                "session_id": None,
                "memory_scope": "session",
                "delegation": {"type": "none"},
            }
        )
        attached = await self._wait("session_attached")
        if (
            not attached.get("session_id")
            or attached.get("memory_scope", "session") != "session"
            or attached.get("delegation", "none") != "none"
        ):
            raise MossError("configuration_error")
        await self.send(
            {
                "action": "session.update",
                "session": {
                    "persona": {"name": "小芽", "prompt": "你是正在听讲的 AI 同学小芽，让孩子当小老师。"},
                    "instructions": prompt,
                    "scenario": {
                        "preset": "normal",
                        "description": "孩子正在讲题，允许短暂停顿，等孩子说完再简短接话。",
                    },
                    "tools": [],
                },
            }
        )
        updated = await self._wait("session.updated")
        if updated.get("tools"):
            raise MossError("configuration_error")
        await self.send({"action": "mic_state", "enabled": True})

    async def finish(self):
        """Stop the regular receive task first. Drain late revisions and the final usage receipt."""
        if self.closed:
            return
        with suppress(MossError, TimeoutError):
            async with asyncio.timeout(5):
                if not self.closing:
                    self.closing = True
                    await self.send({"action": "session.close"})
                while not self.closed:
                    await self.recv()


@asynccontextmanager
async def open_live(prompt: str):
    try:
        socket = await _DirectConnect(
            URL,
            additional_headers={"Authorization": "Bearer " + _key()},
            proxy=None,
            compression=None,
            open_timeout=10,
            close_timeout=1,
            max_size=1048576,
            logger=_WIRE,
        )
    except InvalidStatus as exc:
        raise _handshake_error(exc.response) from None
    except TimeoutError:
        raise MossError("timeout") from None
    except (WebSocketException, OSError):
        raise MossError() from None
    conn = MossConnection(socket)
    try:
        try:
            async with asyncio.timeout(12):
                await conn.attach(prompt)
        except TimeoutError:
            raise MossError("timeout") from None
        yield conn
    finally:
        # A disconnected client has no need to wait for metering. Stop upstream promptly.
        if not conn.closing and not conn.closed:
            with suppress(MossError, TimeoutError):
                async with asyncio.timeout(1):
                    await conn.send({"action": "session.close"})
        with suppress(WebSocketException, OSError):
            await socket.close()
