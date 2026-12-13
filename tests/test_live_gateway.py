"""Exercise the WebSocket wire protocol without private material, models or external services."""

import asyncio
import hashlib
import json
import re
import secrets
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from server import companion, live, live_gateway, live_tools, local_live, moss
from server.live_sessions import Invalid, Sessions, event

ORIGIN = "http://127.0.0.1:18770"
BASE = "ws://127.0.0.1:18770/v1/realtime"
URL = BASE + "?model=moss-live-1.1"
AUTH = secrets.token_urlsafe(32)
VOICES = [
    {"id": "local-melo", "name": "小芽", "language": "zh/en"},
    {"id": "local-huihui", "name": "Huihui", "language": "zh"},
]


class FakeSession(local_live.LocalConnection):
    def __init__(self, prompt):
        async def generate(prompt, turns):
            yield "你能解释一下吗？"

        super().__init__(
            prompt,
            SimpleNamespace(transcribe=lambda pcm: "我来说。", synthesize=lambda text: bytes(1920)),
            SimpleNamespace(reply=generate),
            lambda block: float(any(block)),
        )
        self.requests = []
        self.pauses = []
        self.media_inputs = []
        self.video = SimpleNamespace(clear_pictures=self.media_inputs.clear)
        self.voice = "local-melo"
        self.toolset = live_tools.LiveTools()

    def set_voice(self, name):
        self.voice = name

    def set_interpretation(self, *options):
        self.interpretation = options

    def update_prompt(self, prompt):
        self.prompt = prompt

    def set_scenario(self, **settings):
        self.scenario = settings

    def set_output(self, **settings):
        self.output = settings

    def reset_mic(self):
        self.listening = None

    def interrupt(self):
        self._interrupt()

    def set_paused(self, paused, vision=False):
        self.pauses.append((paused, vision))

    tools = companion.Companion.tools

    async def media(self, frame):
        self.media_inputs.append(frame)
        if isinstance(frame, dict) and frame["action"] == "media.configure":
            return [event("media.configured", video={"stream": {"codec": "vp8"}}, error="")]
        return []

    async def create_response(self, *, instructions=None, speech=None, event_id=None, result=None):
        self.tool_result = result
        self.requests.append((instructions, speech, self.turns.copy()))
        self.number += 1
        self.speaking = turn = local_live._Turn(str(self.number), bytearray())
        turn.draft = self._task(asyncio.sleep(5))
        self._emit("response.created", **turn.ids, kind="speech", client_event_id=event_id)
        pending = asyncio.Queue()
        pending.put_nowait((speech or "你好。", bytes(1920)))
        pending.put_nowait(None)
        await self._play(turn, pending)


def expect(ws, kind):
    frame = ws.receive_json()
    if frame["action"] != kind:
        raise AssertionError(f"Expected {kind}, got {frame}")
    return frame["data"]


def send(ws, action, **body):
    ws.send_json(dict(action=action, **body))


class GatewayCase(unittest.TestCase):
    def setUp(self):
        self.calls = []

        @asynccontextmanager
        async def engine(prompt):
            conn = FakeSession(prompt)
            self.calls.append(conn)
            try:
                yield conn
            finally:
                await conn.close()

        self.launcher = Path(self.enterContext(tempfile.TemporaryDirectory())) / "open.html"
        app = live_gateway.create_app(AUTH, engine=engine, launcher=self.launcher, voices=VOICES)
        self.client = self.enterContext(TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 18888)))

    def socket(self, path=URL):
        return self.client.websocket_connect(path, headers={"Authorization": "Bearer " + AUTH})

    def attach(self, ws, **body):
        send(ws, "attach_session", **body)
        return expect(ws, "session_attached")["session_id"]

    def test_browser_bootstrap_requires_local_secret_and_ticket_is_single_use(self):
        fingerprint = self.client.get("/local/instance").text
        self.assertEqual(fingerprint, hashlib.sha256(self.launcher.read_bytes()).hexdigest())
        with self.assertRaises(WebSocketDisconnect), self.client.websocket_connect(URL):
            self.fail("missing authorization")
        code = re.search(r"/#([\w-]+)", self.launcher.read_text(encoding="utf-8"))[1]
        headers = {"Origin": ORIGIN, "X-Local-Live": "1"}
        self.assertEqual(self.client.post("/local/ticket", headers=headers).status_code, 403)
        self.assertEqual(
            self.client.post(
                "/local/ticket", headers={**headers, "Origin": "https://example.org"}, json={"code": code}
            ).status_code,
            403,
        )
        bootstrap = self.client.post("/local/ticket", headers=headers, json={"code": code}).json()
        new_fingerprint = self.client.get("/local/instance").text
        self.assertNotEqual(fingerprint, new_fingerprint)
        self.assertEqual(new_fingerprint, hashlib.sha256(self.launcher.read_bytes()).hexdigest())
        self.assertEqual([v["id"] for v in bootstrap["voices"]], [v["id"] for v in VOICES])
        token = bootstrap["ticket"]
        self.assertNotEqual(token, AUTH)
        self.assertEqual(self.client.post("/local/ticket", headers=headers).status_code, 200)
        params = {"headers": {"Origin": ORIGIN}, "subprotocols": ["live-v1", "bearer." + token]}
        with self.client.websocket_connect(URL, **params) as ws:
            self.assertEqual(ws.accepted_subprotocol, "live-v1")
            self.attach(ws)
        with self.assertRaises(WebSocketDisconnect), self.client.websocket_connect(URL, **params):
            self.fail("replayed WS ticket accepted")
        self.client.cookies.clear()
        self.assertEqual(
            self.client.post("/local/ticket", headers=headers, json={"code": code}).status_code, 403
        )

    def test_list_and_change_local_voices(self):
        path = "/v1/audio/voices"
        headers = {"Authorization": "Bearer " + AUTH}
        self.assertEqual(self.client.get(path).status_code, 401)
        page = self.client.get(path + "?limit=1", headers=headers).json()
        self.assertEqual(page["first_id"], "local-melo")
        self.assertEqual(page["data"][0]["object"], "audio.voice")
        self.assertTrue(page["has_more"])
        page = self.client.get(path, params={"after": page["next_cursor"]}, headers=headers).json()
        self.assertEqual(page["last_id"], "local-huihui")
        self.assertFalse(page["has_more"])
        self.assertEqual(self.client.get(path + "?after=missing", headers=headers).status_code, 400)
        with self.socket() as ws:
            session = self.attach(ws)
            send(ws, "change_voice", voice_name="local-huihui")
            self.assertEqual(expect(ws, "voice_changed")["name"], "local-huihui")
            send(ws, "change_voice", voice_name="invalid")
            self.assertEqual(expect(ws, "error")["error"]["code"], "unsupported_voice")
            self.assertEqual(self.calls[-1].voice, "local-huihui")
            send(ws, "session.close")
            expect(ws, "session.closed")
        with self.socket() as ws:
            self.attach(ws, session_id=session)
            self.assertEqual(self.calls[-1].voice, "local-huihui")
        with self.socket() as ws:
            self.attach(ws)
            self.assertEqual(self.calls[-1].voice, "local-melo")

    def test_client_can_use_existing_moss_adapter(self):
        with self.socket() as ws:

            class Adapter:
                async def send(self, data):
                    if isinstance(data, bytes):
                        ws.send_bytes(data)
                    else:
                        ws.send_text(data)

                async def recv(self):
                    frame = ws.receive()
                    return frame.get("bytes") or frame.get("text")

            async def exercise():
                conn = moss.MossConnection(Adapter())
                prompt = live.PROMPT + json.dumps({"question": "勾股定理"})
                await conn.attach(prompt)
                self.assertEqual(self.calls[-1].prompt, prompt)
                await conn.send(b"\x01\x02" * 2048 + bytes(22000))
                await conn._wait("response.audio.done")
                await conn.send(
                    dict(action="playback.chunk.completed", run_id="reply-1", turn_id="1", chunk_id="1")
                )
                await conn.send(dict(action="playback.completed", run_id="reply-1", turn_id="1"))
                await conn._wait("response.ended")
                await conn.finish()
                self.assertTrue(conn.closed)
                self.assertIn("audio_duration_ms", conn.usage)
                self.assertEqual(conn.turns, [{"text": "我来说。", "reply": "你能解释一下吗？"}])

            asyncio.run(exercise())

    def test_update_atomicity_and_append_deduplication(self):
        with self.socket() as ws:
            self.attach(ws)
            send(ws, "session.update", session={"instructions": "简明", "reply_language": "zh"})
            self.assertFalse(expect(ws, "session.updated")["error"])
            before = self.calls[-1].prompt
            send(ws, "session.update", session={"instructions": "不要保留", "reply_language": "zh-CN"})
            self.assertTrue(expect(ws, "session.updated")["error"])
            self.assertEqual(self.calls[-1].prompt, before)
            for _ in range(2):
                send(ws, "session.instructions.append", content="第一条", event_id="a")
                self.assertEqual(expect(ws, "session.instructions.appended")["client_event_id"], "a")
            self.assertEqual(self.calls[-1].prompt.count("第一条"), 1)
            send(ws, "session.instructions.append", content="第二条", event_id="a")
            self.assertEqual(expect(ws, "error")["error"]["code"], "event_id_conflict")
            send(ws, "session.update", session={"tools": [{"name": "new"}], "instructions": "bad"})
            self.assertEqual(expect(ws, "error")["error"]["code"], "invalid_public_request")
            self.assertNotIn("bad", self.calls[-1].prompt)
            send(ws, "ping", timestamp=82)
            self.assertEqual(expect(ws, "pong")["client_timestamp"], 82)

    def test_reconnect_restores_only_own_history_and_forget_destroys_it(self):
        url = URL + "&user=alice"
        with self.socket(url) as ws:
            session = self.attach(ws)
            for i in range(2):
                item = {"id": "note", "type": "message", "role": "user", "content": f"笔记{i}"}
                send(ws, "conversation.item.create", item=item)
                self.assertEqual(expect(ws, "conversation.item.created")["replaced"], bool(i))
            send(ws, "session.close")
            expect(ws, "session.closed")
        with self.socket(URL + "&user=bob") as ws:
            send(ws, "attach_session", session_id=session)
            self.assertEqual(expect(ws, "error")["error"]["code"], "session_option_mismatch")
        with self.socket(url) as ws:
            self.assertEqual(session, self.attach(ws, session_id=session))
            self.assertEqual(self.calls[-1].turns, [{"text": "笔记1", "reply": ""}])
            send(ws, "conversation.item.retrieve", item_id="note")
            self.assertEqual(expect(ws, "conversation.item.retrieved")["item"]["content"], "笔记1")
            send(ws, "conversation.item.delete", item_id="note")
            expect(ws, "conversation.item.deleted")
            self.assertEqual(self.calls[-1].turns, [])
            send(ws, "session.close", forget=True)
            expect(ws, "session.closed")
        with self.socket(url) as ws:
            send(ws, "attach_session", session_id=session)
            expect(ws, "error")

    def test_initial_pause_and_speech_wake(self):
        with self.socket() as ws:
            self.attach(ws)
            send(ws, "session.update", session={"wake_policy": {"type": "speech"}, "idle_timeout_s": 5})
            expect(ws, "session.updated")
            self.assertEqual(expect(ws, "session.paused")["reason"], "wait_for_speech")
            ws.send_bytes(bytes(1000))
            send(ws, "mic_state", enabled=True)
            ws.send_bytes(b"\x01\x02" * 1200)
            self.assertEqual(expect(ws, "session.resumed")["reason"], "speech")
            expect(ws, "input.speech.started")
            self.assertEqual(self.calls[-1].pauses, [(True, False), (False, False)])
            send(ws, "session.close")
            expect(ws, "input.speech.stopped")
            expect(ws, "input.transcript.done")
            expect(ws, "session.closed")

    def test_programmatic_speech_and_cancellation(self):
        with self.socket() as ws:
            self.attach(ws)
            send(ws, "media.output.configure", volume_db=4)
            self.assertEqual(expect(ws, "media.output.configured")["volume_db"], 4)
            send(ws, "media.output.configure", speed=2)
            expect(ws, "error")
            self.assertEqual(self.calls[-1].output["speed"], 1)
            send(ws, "response.create", response={"speech": "测试。"}, event_id="hello")
            self.assertEqual(expect(ws, "response.created")["client_event_id"], "hello")
            expect(ws, "response.audio.started")
            expect(ws, "output.transcript.updated")
            expect(ws, "response.audio.context")
            self.assertEqual(len(ws.receive_bytes()), 1920)
            expect(ws, "output.transcript.done")
            expect(ws, "response.audio.done")
            send(ws, "response.create", response={"speech": "再试。"}, event_id="later")
            send(ws, "response.cancel", event_id="later")
            expect(ws, "response.cancelled")
            send(ws, "response.cancel", event_id="hello")
            expect(ws, "response.audio.stop")
            expect(ws, "response.interrupted")
            send(ws, "ping")
            expect(ws, "pong")

    def test_server_playback_and_tagged_video(self):
        with self.socket() as ws:
            self.attach(ws)
            send(ws, "media.mode", binary_protocol="tagged-v1")
            send(
                ws,
                "media.configure",
                video={"stream": {"codecs": ["vp8"]}},
                playback="server",
                output_audio={"sample_rate": 16000},
            )
            self.assertFalse(expect(ws, "media.configured")["error"])
            ws.send_bytes(b"\x05test")
            expect(ws, "error")
            send(ws, "video.state", source="camera", enabled=True)
            ws.send_bytes(b"\x05test")
            send(ws, "response.create", response={"instructions": "说你好"})
            expect(ws, "response.created")
            self.assertEqual(self.calls[-1].media_inputs[-1], b"\x05test")
            expect(ws, "response.audio.started")
            expect(ws, "output.transcript.updated")
            expect(ws, "response.audio.context")
            self.assertEqual(len(ws.receive_bytes()), 640)
            expect(ws, "output.transcript.done")
            expect(ws, "response.audio.done")
            self.assertEqual(expect(ws, "response.ended")["status"], "completed")

    def test_tool_result_received_during_playback_survives_cancel_and_busy_retry(self):
        tool = {
            "type": "function",
            "name": "lookup",
            "description": "查找本地笔记",
            "execution_mode": "async_query",
            "read_only": True,
        }
        with self.socket() as ws:
            self.attach(ws)
            send(ws, "session.update", session={"tools": [tool]})
            self.assertEqual(expect(ws, "session.updated")["tools"], ["lookup"])
            engine = self.calls[-1]
            # Seed the pending request without invoking the language model.
            call = live_tools.Call("lookup", {}, "async_query", {}, "key", "task")
            engine.toolset.pending[call.key] = call
            send(ws, "response.create", response={"speech": "稍等。"})
            run = expect(ws, "response.created")["run_id"]
            expect(ws, "response.audio.started")
            expect(ws, "output.transcript.updated")
            expect(ws, "response.audio.context")
            ws.receive_bytes()
            expect(ws, "output.transcript.done")
            expect(ws, "response.audio.done")
            result = {"type": "function_call_output", "call_id": call.key, "output": "笔记"}
            send(ws, "conversation.item.create", item=result)
            self.assertEqual(expect(ws, "conversation.item.created")["item"]["call_id"], call.key)
            send(ws, "response.create", response={"call_ids": [call.key]})
            self.assertEqual(expect(ws, "error")["error"]["code"], "response_busy")
            send(ws, "response.cancel", run_id=run)
            expect(ws, "response.audio.stop")
            expect(ws, "response.interrupted")
            send(ws, "response.create", response={"call_ids": [call.key]})
            self.assertNotEqual(expect(ws, "response.created")["run_id"], run)
            self.assertIn("笔记", engine.tool_result)
            self.assertFalse(engine.toolset.pending)

    def test_interpretation_limits(self):
        with self.socket(BASE + "/interpret?model=moss-live-1.1&source=en&target=zh&bidirectional=1") as ws:
            self.attach(ws)
            self.assertEqual(self.calls[-1].interpretation, ("en", "zh", True))
            send(ws, "response.create", response={"speech": "不播报"})
            self.assertEqual(expect(ws, "error")["error"]["code"], "invalid_request")
            send(ws, "media.mode", binary_protocol="tagged-v1")
            send(ws, "mic_state", enabled=True)
            ws.send_bytes(b"\x00" + b"\x01\x01" * 2048 + bytes(22000))
            expect(ws, "input.speech.started")
            expect(ws, "input.speech.stopped")
            self.assertIn("audio_end_ms", expect(ws, "input.transcript.done"))
            self.assertIn("source_start_ms", expect(ws, "response.audio.started"))

    def test_session_access_is_bounded(self):
        sessions = Sessions()
        history = sessions.attach("a", {})
        with self.assertRaises(Invalid):
            sessions.attach("a", {"session_id": history.id})
        with self.assertRaises(Invalid):
            sessions.attach("", {"memory_scope": "user"})
        sessions.release(history)
        history.detached -= 1801
        with self.assertRaises(Invalid):
            sessions.attach("a", {"session_id": history.id})

    def test_memory_is_explicit_tenant_scoped_and_expiring(self):
        sessions = Sessions()
        shared = {"memory_scope": "user"}
        original = sessions.attach("alice", shared)
        original.write("user", "我喜欢蓝色。")
        original.facts = "本场资料"
        with self.assertRaises(Invalid):
            sessions.attach("alice", shared)
        sessions.release(original)
        for principal, user, scope in (
            ("operator", "alice", "session"),
            ("operator", "bob", "user"),
            ("browser1", "alice", "user"),
        ):
            frame = {"memory_scope": scope}
            with self.assertRaises(Invalid):
                sessions.attach(user, {**frame, "session_id": original.id}, principal)
            private = sessions.attach(user, frame, principal)
            self.assertEqual(private.turns(), [])
            sessions.release(private)
        new = sessions.attach("alice", shared)
        self.assertNotEqual(new.id, original.id)
        self.assertEqual(new.turns(), [{"text": "我喜欢蓝色。", "reply": ""}])
        self.assertFalse(new.facts)
        for i in range(70):
            new.write("user", str(i))
        self.assertEqual(len(new.items), 64)
        self.assertEqual(new.turns()[0]["text"], "6")
        sessions.release(new)
        original.detached -= 1801
        new.detached -= 1801
        self.assertFalse(sessions.attach("alice", shared).items)

    def test_shared_user_memory_denies_images_and_purges_on_command(self):
        url = URL + "&user=alice"
        with self.socket(url) as ws:
            send(ws, "attach_session", memory_scope="user")
            data = expect(ws, "session_attached")
            self.assertEqual(data["memory_scope"], "user")
            item = {"type": "message", "role": "user", "id": "note", "content": "仅供本用户"}
            send(ws, "conversation.item.create", item=item)
            expect(ws, "conversation.item.created")
            send(ws, "session.close")
            expect(ws, "session.closed")
        with self.socket(url) as ws:
            self.attach(ws, memory_scope="user")
            self.assertEqual(self.calls[-1].turns[0]["text"], "仅供本用户")
            send(ws, "media.mode", binary_protocol="tagged-v1")
            send(ws, "media.configure", video={"stream": {"codecs": ["vp8"]}})
            self.assertTrue(expect(ws, "media.configured")["error"])
            send(ws, "visual.watch", condition="观察")
            expect(ws, "error")
            send(ws, "conversation.item.create", item={**item, "content": [{"type": "input_image"}]})
            expect(ws, "error")
            self.assertEqual(self.calls[-1].media_inputs, [])
            send(ws, "session.memory.clear")
            expect(ws, "session.memory.cleared")
            self.assertEqual(self.calls[-1].turns, [])
            send(ws, "conversation.item.retrieve", item_id="note")
            expect(ws, "error")
            send(ws, "conversation.item.create", item=item)
            expect(ws, "conversation.item.created")
            send(ws, "session.close", forget=True)
            expect(ws, "session.closed")
        with self.socket(url) as ws:
            self.attach(ws, memory_scope="user")
            self.assertEqual(self.calls[-1].turns, [])
        with self.socket(url) as ws:
            send(ws, "attach_session", memory_scope="user", session_id=data["session_id"])
            expect(ws, "error")

    def test_current_picture_is_discarded_on_delete_or_replacement(self):
        with self.socket() as ws:
            self.attach(ws)
            image = {"type": "message", "role": "user", "content": [{"type": "input_image"}]}
            for key in ("prev", "current"):
                send(ws, "conversation.item.create", item={**image, "id": key})
                expect(ws, "conversation.item.created")
            send(ws, "conversation.item.delete", item_id="prev")
            expect(ws, "conversation.item.deleted")
            self.assertTrue(self.calls[-1].media_inputs)
            send(ws, "conversation.item.create", item={**image, "id": "current", "content": "新文本"})
            expect(ws, "conversation.item.created")
            self.assertFalse(self.calls[-1].media_inputs)
            send(ws, "conversation.item.create", item={**image, "id": "current"})
            expect(ws, "conversation.item.created")
            send(ws, "conversation.item.delete", item_id="current")
            expect(ws, "conversation.item.deleted")
            self.assertFalse(self.calls[-1].media_inputs)
