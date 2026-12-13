"""MOSS wire protocol fixtures. No real credentials, sound devices or external calls."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from websockets.exceptions import InvalidStatus

from server import moss


def event(action, **data):
    return json.dumps({"action": action, "data": data})


ATTACHED = event("session_attached", session_id="test-session", delegation="none", memory_scope="session")
READY = event("session.updated", error="", tools=[])
SECRET = "synthetic-placeholder"
DIRECT = moss._DirectConnect


class MossCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, MOSS_API_KEY=SECRET))
        self.socket = AsyncMock()
        self.connect = self.enterContext(patch.object(moss, "_DirectConnect", new_callable=AsyncMock))
        self.connect.return_value = self.socket

    def sent(self):
        return [
            json.loads(c.args[0]) if isinstance(c.args[0], str) else c.args[0]
            for c in self.socket.send.await_args_list
        ]

    def test_config_is_local_and_overridable(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "moss_api.txt"
            with patch.object(moss, "KEY_FILE", file):
                os.environ.pop("MOSS_API_KEY")
                self.assertFalse(moss.configured())
                for data in (SECRET, "Key:\n" + SECRET, "MOSS_API_KEY=" + SECRET):
                    file.write_text(data, encoding="utf-8-sig")
                    self.assertTrue(moss.configured())
                    self.assertEqual(moss._key(), SECRET)
                os.environ["MOSS_API_KEY"] = ""
                self.assertFalse(moss.configured())
                os.environ["MOSS_API_KEY"] = "abc\r\ninjected"
                self.assertFalse(moss.configured())
        self.connect.assert_not_called()

    async def test_wait_for_configuration_ack_then_audio_and_close(self):
        self.socket.recv.side_effect = [
            ATTACHED,
            READY,
            event("input.speech.started"),
            b"\x01\x02",
            event("session.closing"),
            event(
                "session.closed",
                usage={
                    "audio_duration_ms": 112,
                    "video_duration_ms": 0,
                    "web_search_count": 0,
                    "name": SECRET,
                },
            ),
        ]
        async with moss.open_live("问一个例子") as conn:
            self.assertEqual(
                self.connect.call_args.args, ("wss://api.mosi.cn/v1/realtime?model=moss-live-1.1",)
            )
            kwargs = self.connect.call_args.kwargs
            self.assertEqual(kwargs["additional_headers"], {"Authorization": "Bearer " + SECRET})
            self.assertIsNone(kwargs["proxy"])
            init, config, mic = self.sent()
            self.assertEqual(
                init,
                dict(
                    action="attach_session",
                    session_id=None,
                    memory_scope="session",
                    delegation={"type": "none"},
                ),
            )
            self.assertEqual(config["session"]["instructions"], "问一个例子")
            self.assertEqual(config["session"]["tools"], [])
            self.assertNotIn(SECRET, str(self.sent()))
            self.assertEqual(mic, dict(action="mic_state", enabled=True))
            await conn.send(b"\x00\x01")
            self.assertEqual(self.sent()[-1], b"\x00\x01")
            self.assertEqual((await conn.recv())["action"], "input.speech.started")
            self.assertEqual(await conn.recv(), b"\x01\x02")
            await conn.finish()
            await conn.finish()
        self.assertEqual(conn.usage, dict(audio_duration_ms=112, video_duration_ms=0, web_search_count=0))
        self.assertEqual(self.sent().count(dict(action="session.close")), 1)
        self.socket.close.assert_awaited_once()

    async def test_input_revisions_and_actual_interrupted_output(self):
        frames = [
            event("input.transcript.updated", turn="1", text="我来"),
            event("input.transcript.done", turn="1", text="我来教你"),
            event("response.created", run_id="a", turn_id="t1", kind="speech"),
            event("input.completed", turn="1", run_id="a", outcome="response"),
            event("output.transcript.updated", run_id="a", text="我想知道"),
            event("output.transcript.updated", run_id="a", text="我想知道条件和原因。"),
            event("input.transcript.done", turn="2", text="打断一下。"),
            event("response.interrupted", run_id="a", text="我想知道条件"),
            event("output.transcript.done", run_id="a", text="不应覆盖实际播放内容"),
            event("input.completed", turn="2", run_id="b", outcome="response"),
            event("response.created", run_id="b", turn_id="t2"),
            event("output.transcript.updated", run_id="b", text="未发声"),
            event("response.ended", run_id="b", status="aborted"),
            event("input.transcript.updated", turn="3", text="只有直角"),
            event("input.transcript.done", text="只有直角三角形。"),
            event("response.created", run_id="c", turn_id="t3"),
            event("response.ended", run_id="c", status="completed"),
            event("output.transcript.done", run_id="c", text="能举个例子吗？"),
        ]
        self.socket.recv.side_effect = [
            ATTACHED,
            READY,
            *frames,
            event("input.transcript.revised", turn="1", text="我来教你勾股定理。"),
            event("session.closed", usage={}),
        ]
        async with moss.open_live("请听讲") as conn:
            for raw in frames:
                self.assertEqual(await conn.recv(), json.loads(raw))
            await conn.finish()
            self.assertEqual(
                conn.turns,
                [
                    {"text": "我来教你勾股定理。", "reply": "我想知道条件"},
                    {"text": "打断一下。", "reply": ""},
                    {"text": "只有直角三角形。", "reply": "能举个例子吗？"},
                ],
            )

    async def test_refused_configuration_never_starts_mic(self):
        for refused in (
            [event("session_attached", session_id="abc", delegation="server")],
            [ATTACHED, event("session.updated", error=SECRET)],
            [ATTACHED, event("session.updated", error="", tools=["other"])],
            [ATTACHED, event("error", error={"code": "permission_error", "message": SECRET})],
            ["invalid " + SECRET],
        ):
            self.socket.reset_mock()
            self.socket.recv.side_effect = refused
            with self.assertRaises(moss.MossError) as caught:
                async with moss.open_live("未授权"):
                    self.fail("prematurely connected")
            self.assertNotIn(SECRET, str(caught.exception))
            self.assertNotIn("mic_state", str(self.sent()))
            self.socket.close.assert_awaited_once()

    async def test_handshake_errors_are_local_messages(self):
        # Authorization must never be forwarded to a host specified in a redirect.
        redirect = InvalidStatus(
            SimpleNamespace(status_code=307, headers={"Location": "wss://other.invalid/"})
        )
        self.assertIs(DIRECT(moss.URL).process_redirect(redirect), redirect)
        for status, code, expected in (
            (401, SECRET, "authentication_error"),
            (403, None, "permission_error"),
            (402, "insufficient_credits", "insufficient_credits"),
            (429, "concurrency_limit_exceeded", "concurrency_limit_exceeded"),
            (429, None, "rate_limit_exceeded"),
            (503, SECRET, "unavailable"),
        ):
            body = json.dumps({"error": {"code": code, "message": SECRET}}).encode()
            self.connect.side_effect = InvalidStatus(SimpleNamespace(status_code=status, body=body))
            with self.assertRaises(moss.MossError) as caught:
                async with moss.open_live("test"):
                    self.fail("prematurely connected")
            self.assertEqual(caught.exception.code, expected)
            self.assertNotIn(SECRET, str(caught.exception))
        self.socket.send.assert_not_awaited()

    async def test_disconnect_and_unknown_usage(self):
        self.socket.recv.side_effect = [ATTACHED, READY, OSError(SECRET)]
        async with moss.open_live("test") as conn:
            await conn.finish()
            self.assertEqual(conn.usage, {})
        self.socket.close.assert_awaited_once()
        self.socket.reset_mock()
        self.socket.recv.side_effect = [ATTACHED, READY]
        async with moss.open_live("test"):
            pass
        self.assertEqual(self.sent()[-1], {"action": "session.close"})
        self.socket.close.assert_awaited_once()
