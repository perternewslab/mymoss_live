"""The WebSocket wire protocol end to end, with scripted speech and no models or network."""

import asyncio
import base64
import json
import secrets
import shutil
import ssl
import subprocess
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from server import codecs, live_gateway, live_public
from server.live_sessions import Sessions, Store
from tests.fakes import SILENCE, make_session, speech

ORIGIN = "http://127.0.0.1:18770"
URL = "ws://127.0.0.1:18770/v1/realtime?model=moss-live-1.1"
AUTH = secrets.token_urlsafe(32)
HEADERS = {"Authorization": "Bearer " + AUTH, "Host": "127.0.0.1:18770"}
VOICES = [
    {"id": "xiaoya", "name": "小芽", "language": "zh"},
    {"id": "luna", "name": "Luna", "language": "en"},
]
ASK = "今天星期几？"


class Factory:
    """Builds one scripted engine per connection and remembers the latest one."""

    def __init__(self):
        self.script, self.labels, self.replies = [ASK], {ASK: "Q"}, {ASK: "今天是星期日。"}
        self.sessions = []

    @asynccontextmanager
    async def __call__(self, history, interpretation=None):
        session = make_session(self.script, self.labels, self.replies, history=history)
        self.sessions.append(session)
        try:
            yield session
        finally:
            await session.close()


class Call:
    """A connected test client with helpers to wait for events."""

    def __init__(self, ws):
        self.ws = ws
        self.seen = []
        self.audio = []

    def send(self, action, **fields):
        self.ws.send_json({"action": action, **fields})

    def until(self, action, limit=400):
        for _ in range(limit):
            message = self.ws.receive()
            if message.get("bytes") is not None:
                self.audio.append(message["bytes"])
                continue
            event = json.loads(message["text"])
            self.seen.append(event)
            if event["action"] == action:
                return event["data"]
        raise AssertionError(f"{action} never arrived; saw {[e['action'] for e in self.seen][-12:]}")

    def attach(self, **options):
        self.send("attach_session", **options)
        return self.until("session_attached")

    def actions(self):
        return [event["action"] for event in self.seen]


class GatewayCase(unittest.TestCase):
    def setUp(self):
        self.factory = Factory()
        self.folder = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.folder.name) / "memory.json")
        self.app = live_gateway.create_app(AUTH, engine=self.factory, voices=VOICES, store=self.store)
        self.client = TestClient(self.app, base_url=ORIGIN, client=("127.0.0.1", 50000))
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.folder.cleanup()

    def connect(self, url=URL, headers=HEADERS, **options):
        return self.client.websocket_connect(url, headers=headers, **options)

    # ---- access -------------------------------------------------------
    def test_requires_the_service_credential_or_a_browser_ticket(self):
        with self.assertRaises(WebSocketDisconnect), self.connect(headers={"Host": "127.0.0.1:18770"}):
            pass
        with self.assertRaises(WebSocketDisconnect), self.connect(headers={**HEADERS, "Host": "evil.example"}):
            pass
        self.assertEqual(self.client.get("/v1/audio/voices", headers={"Host": "127.0.0.1:18770"}).status_code, 401)
        listing = self.client.get("/v1/audio/voices?limit=1", headers=HEADERS).json()
        self.assertEqual((listing["data"][0]["id"], listing["has_more"], listing["next_cursor"]), ("xiaoya", True, "xiaoya"))
        self.assertEqual(listing["data"][0]["object"], "audio.voice")

    def test_browser_ticket_is_single_use(self):
        with tempfile.TemporaryDirectory() as folder:
            launcher = Path(folder) / "open.html"
            app = live_gateway.create_app(AUTH, engine=self.factory, voices=VOICES, launcher=launcher)
            with TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 50001)) as client:
                code = launcher.read_text("utf-8").split("#")[1].split('"')[0]
                headers = {"Origin": ORIGIN, "X-Local-Live": "1", "Host": "127.0.0.1:18770"}
                self.assertEqual(client.post("/local/ticket", json={"code": "wrong"}, headers=headers).status_code, 403)
                ticket = client.post("/local/ticket", json={"code": code}, headers=headers).json()["ticket"]
                self.assertNotIn(code, launcher.read_text("utf-8"))  # the launcher code rotates once used
                browser = {"Origin": ORIGIN, "Host": "127.0.0.1:18770"}
                with client.websocket_connect(URL, headers=browser, subprotocols=["live-v1", "bearer." + ticket]) as ws:
                    Call(ws).attach()
                with self.assertRaises(WebSocketDisconnect), client.websocket_connect(
                    URL, headers=browser, subprotocols=["live-v1", "bearer." + ticket]
                ):
                    pass

    def test_first_message_must_attach_and_model_must_be_known(self):
        with self.connect() as ws:
            ws.send_json({"action": "ping"})
            self.assertEqual(json.loads(ws.receive()["text"])["data"]["error"]["code"], "invalid_public_request")
        with self.connect(URL.replace("moss-live-1.1", "other")) as ws:
            ws.send_json({"action": "attach_session"})
            self.assertEqual(json.loads(ws.receive()["text"])["action"], "error")

    # ---- configuration ------------------------------------------------
    def test_session_update_is_atomic_and_voices_can_change(self):
        with self.connect() as ws:
            call = Call(ws)
            attached = call.attach()
            self.assertEqual((attached["memory_scope"], attached["delegation"]), ("session", "none"))
            call.send("session.update", session={"persona": {"name": "小安"}, "reply_language": "ja", "idle_timeout_s": 10})
            updated = call.until("session.updated")
            self.assertEqual((updated["error"], updated["reply_language"]), ("", "ja"))
            call.send("session.update", session={"reply_language": "zh-CN", "instructions": "不会生效"})
            self.assertIn("reply_language", call.until("session.updated")["error"])
            session = self.factory.sessions[-1]
            self.assertEqual((session.prefs.reply_language, session.prefs.instructions), ("ja", ""))
            call.send("change_voice", voice_name="luna")
            self.assertEqual(call.until("voice_changed")["name"], "luna")
            self.assertEqual(session.voice, "luna")
            call.send("change_voice", voice_name="nobody")
            self.assertEqual(call.until("error")["error"]["code"], "unsupported_voice")
            call.send("client_context.update", context={"time_zone": "Australia/Sydney", "location": {"latitude": -33.9, "longitude": 151.2}})
            self.assertTrue(call.until("client_context.updated")["accepted"])
            call.send("client_context.update", context={"time_zone": "Mars/Olympus"})
            self.assertFalse(call.until("client_context.updated")["accepted"])
            call.send("media.output.configure", speed=1.2, volume_db=3)
            self.assertEqual(call.until("media.output.configured")["speed"], 1.2)
            call.send("media.output.configure", speed=3)
            self.assertEqual(call.until("error")["error"]["code"], "invalid_public_request")

    # ---- conversation -------------------------------------------------
    def test_spoken_question_gets_a_spoken_answer(self):
        with self.connect() as ws:
            call = Call(ws)
            call.attach()
            call.send("media.configure", playback="server")
            self.assertEqual(call.until("media.configured")["playback"], "server")
            call.send("mic_state", enabled=True)
            for frame in [speech(1)] * 14 + [SILENCE] * 22:
                ws.send_bytes(frame)
            done = call.until("input.transcript.done")
            self.assertEqual(done["text"], ASK)
            ended = call.until("response.ended")
            self.assertEqual(ended["status"], "completed")
            actions = call.actions()
            self.assertLess(actions.index("response.created"), actions.index("response.audio.started"))
            self.assertIn("input.completed", actions)
            self.assertTrue(call.audio and all(len(pcm) % 2 == 0 for pcm in call.audio))
            call.send("conversation.item.retrieve", item_id=ended["item_id"])
            self.assertEqual(call.until("conversation.item.retrieved")["item"]["content"], "今天是星期日。")
            call.send("session.close")
            closed = call.until("session.closed")
            self.assertEqual(set(closed["usage"]), {"audio_duration_ms", "video_duration_ms", "web_search_count"})

    def test_application_speech_queue_and_cancel(self):
        with self.connect() as ws:
            call = Call(ws)
            call.attach()
            self.factory.sessions[-1].lead = 0.4  # deliver at playback speed so the first reply stays busy
            call.send("response.create", event_id="a", response={"speech": "第一条播报，内容比较长，需要一点时间才能播完。"})
            first = call.until("response.created")
            self.assertEqual(first["client_event_id"], "a")
            for name in "bcdefghi":
                call.send("response.create", event_id=name, response={"speech": "排队的播报。"})
            call.send("response.create", event_id="j", response={"speech": "第九条。"})
            self.assertEqual(call.until("error")["error"]["code"], "response_queue_full")
            call.send("response.cancel", event_id="c")
            self.assertEqual(call.until("response.cancelled")["client_event_id"], "c")
            call.send("response.create", response={"speech": "a", "instructions": "b"})
            self.assertEqual(call.until("error")["error"]["code"], "invalid_response_request")
            call.send("response.cancel", run_id=first["run_id"])
            stopped = call.until("response.interrupted")
            self.assertEqual(stopped["run_id"], first["run_id"])
            self.assertEqual(call.until("response.created")["client_event_id"], "b")

    def test_tool_round_trip_over_the_wire(self):
        result = {"condition": "小雨"}
        self.factory.replies = {
            "*": lambda messages: {"name": "get_weather", "arguments": {"city": "上海"}},
            "tool:" + json.dumps(result, ensure_ascii=False, separators=(",", ":")): "上海明天有小雨。",
        }
        tool = {"type": "function", "name": "get_weather", "description": "查询天气",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
        with self.connect() as ws:
            call = Call(ws)
            call.attach()
            call.send("session.update", session={"tools": [tool, {**tool, "name": "get_weather"}]})
            self.assertNotEqual(call.until("session.updated")["error"], "")  # duplicate names are refused
            call.send("session.update", session={"tools": [tool]})
            self.assertEqual(call.until("session.updated")["tools"], ["get_weather"])
            call.send("media.configure", playback="server")
            call.until("media.configured")
            call.send("conversation.item.create", item={"type": "message", "role": "user", "content": "上海明天天气如何"})
            call.until("conversation.item.created")
            call.send("response.create", response={"instructions": "回答用户的问题。"})
            proposal = call.until("response.function_call_arguments.done")
            self.assertEqual(json.loads(proposal["arguments"]), {"city": "上海"})
            call.send("response.create", response={"call_ids": [proposal["call_id"]]})
            self.assertEqual(call.until("error")["error"]["code"], "unknown_call_id")  # no result yet
            call.send("conversation.item.create", item={"type": "function_call_output", "call_id": proposal["call_id"], "output": result})
            self.assertEqual(call.until("conversation.item.created")["item"]["call_id"], proposal["call_id"])
            call.send("response.create", response={"call_ids": [proposal["call_id"]]})
            self.assertEqual(call.until("output.transcript.done")["text"], "上海明天有小雨。")
            self.assertEqual(call.until("response.ended")["status"], "completed")

    def test_history_items_can_be_written_replaced_read_and_deleted(self):
        with self.connect() as ws:
            call = Call(ws)
            call.attach()
            call.send("conversation.item.create", item={"type": "message", "id": "note-1", "role": "user", "content": "我叫小明。"})
            self.assertFalse(call.until("conversation.item.created")["replaced"])
            call.send("conversation.item.create", item={"type": "message", "id": "note-1", "role": "user", "content": "我叫小红。"})
            self.assertTrue(call.until("conversation.item.created")["replaced"])
            call.send("conversation.item.create", item={"type": "message", "id": "note-1", "role": "assistant", "content": "x"})
            self.assertEqual(call.until("error")["error"]["code"], "invalid_item")
            call.send("conversation.item.create", item={"type": "message", "id": "item_x", "role": "user", "content": "x"})
            self.assertEqual(call.until("error")["error"]["code"], "invalid_item")
            call.send("conversation.item.retrieve", item_id="note-1")
            self.assertEqual(call.until("conversation.item.retrieved")["item"]["content"], "我叫小红。")
            call.send("conversation.item.delete", item_id="note-1")
            self.assertEqual(call.until("conversation.item.deleted")["item_id"], "note-1")
            call.send("conversation.item.retrieve", item_id="note-1")
            self.assertEqual(call.until("error")["error"]["code"], "unknown_item")

    # ---- memory -------------------------------------------------------
    def test_user_memory_survives_a_restart_and_is_erased_on_request(self):
        url = URL + "&user=u1"
        with self.connect(url) as ws:
            call = Call(ws)
            self.assertEqual(call.attach(memory_scope="user")["memory_scope"], "user")
            call.send("conversation.item.create", item={"type": "message", "id": "fact", "role": "user", "content": "我对花生过敏。"})
            call.until("conversation.item.created")
            call.send("session.close")
            call.until("session.closed")
        self.assertIn("花生", self.store.path.read_text("utf-8"))
        restarted = Sessions(self.store)  # a new process reads the same file
        self.assertEqual([s.user for s in restarted.records.values()], ["u1"])
        self.app.state.sessions.records.clear()
        self.app.state.sessions.records.update(restarted.records)
        with self.connect(url) as ws:
            call = Call(ws)
            call.attach(memory_scope="user")
            call.send("conversation.item.retrieve", item_id="fact")
            self.assertEqual(call.until("conversation.item.retrieved")["item"]["content"], "我对花生过敏。")
            call.send("session.memory.clear")
            call.until("session.memory.cleared")
        self.assertNotIn("花生", self.store.path.read_text("utf-8"))
        with self.connect(URL + "&user=u2") as ws:
            call = Call(ws)
            call.attach(memory_scope="user")
            call.send("conversation.item.retrieve", item_id="fact")
            self.assertEqual(call.until("error")["error"]["code"], "unknown_item")
        with self.connect() as ws:
            ws.send_json({"action": "attach_session", "memory_scope": "user"})
            self.assertEqual(json.loads(ws.receive()["text"])["data"]["error"]["code"], "memory_scope_requires_user")

    def test_unsupported_delegation_is_refused_not_faked(self):
        with self.connect() as ws:
            ws.send_json({"action": "attach_session", "delegation": {"type": "server"}})
            self.assertEqual(json.loads(ws.receive()["text"])["data"]["error"]["code"], "delegation_unavailable")

    # ---- media --------------------------------------------------------
    def test_compressed_downlink_and_uplink(self):
        if "opus" not in codecs.Output.available():
            self.skipTest("PyAV with libopus is not installed")
        with self.connect() as ws:
            call = Call(ws)
            call.attach()
            call.send("media.configure", output_audio={"format": "opus"}, input_audio={"format": "opus"}, playback="server")
            configured = call.until("media.configured")
            self.assertEqual((configured["error"], configured["output_audio"]["framing"], configured["profile"]), ("", "mld1", "custom"))
            call.send("media.configure", output_audio={"format": "pcm16", "sample_rate": 44100})
            self.assertNotEqual(call.until("media.configured")["error"], "")
            call.send("response.create", response={"speech": "压缩音频测试。"})
            call.until("response.ended")
            self.assertTrue(call.audio and all(chunk[:4] == b"MLD1" for chunk in call.audio))
            packets = [p for chunk in call.audio for p in codecs.unpack_table(chunk)]
            self.assertTrue(packets)
            # The same packets are valid microphone input.
            decoded = codecs.Input("opus").decode(codecs.pack_table(packets[:5]))
            self.assertGreater(len(decoded), 0)
            self.assertEqual(len(decoded) % 2, 0)

    def test_still_image_is_attached_to_the_next_answer(self):
        from io import BytesIO

        from PIL import Image

        buffer = BytesIO()
        Image.new("RGB", (64, 48), "red").save(buffer, "PNG")
        url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        with self.connect() as ws:
            call = Call(ws)
            call.attach()
            call.send("media.configure", playback="server")
            call.until("media.configured")
            content = [{"type": "input_text", "text": "图里是什么颜色？"}, {"type": "input_image", "image_url": url}]
            call.send("conversation.item.create", item={"type": "message", "role": "user", "content": content})
            call.until("conversation.item.created")
            call.send("response.create", response={"instructions": "回答用户的问题。"})
            call.until("response.ended")
            request = self.factory.sessions[-1].brain.requests[-1]["messages"][-1]
            self.assertEqual(request["content"][0]["type"], "image_url")
            self.assertTrue(request["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
            call.send("conversation.item.create", item={"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]})
            self.assertEqual(call.until("error")["error"]["code"], "invalid_public_request")

    def test_interpretation_endpoint_validates_languages(self):
        base = "ws://127.0.0.1:18770/v1/realtime/interpret?model=moss-live-1.1"
        for query in ("", "&target=xx", "&source=zh&target=zh", "&target=en&bidirectional=1"):
            with self.connect(base + query) as ws:
                ws.send_json({"action": "attach_session"})
                self.assertEqual(json.loads(ws.receive()["text"])["action"], "error", query)
        with self.connect(base + "&source=zh&target=tr") as ws:
            call = Call(ws)
            call.attach()
            call.send("session.update", session={})
            self.assertEqual(call.until("error")["error"]["code"], "invalid_request")


class LateWorker:
    """A runtime whose synthesis worker is not up yet when the gateway starts, as on a cold start of all services."""

    def __init__(self):
        self.up = False

    async def start(self):
        pass

    async def close(self):
        pass

    async def voices(self):
        if not self.up:
            raise ConnectionError("synthesis worker is still loading")
        return VOICES

    def default_voice(self, ids):
        return "xiaoya" if "xiaoya" in ids else None


class ColdStart(unittest.TestCase):
    def test_voice_list_arrives_once_the_synthesis_worker_is_up(self):
        worker, factory = LateWorker(), Factory()
        app = live_gateway.create_app(AUTH, engine=factory, runtime=worker, delegations={"none"})
        with TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 50000)) as client:
            self.assertEqual(client.get("/v1/audio/voices", headers=HEADERS).json()["data"], [])
            worker.up = True
            live_gateway.time.sleep(2.1)  # the gateway asks again at most every two seconds
            listed = client.get("/v1/audio/voices", headers=HEADERS).json()["data"]
            self.assertEqual([voice["id"] for voice in listed], ["xiaoya", "luna"])
            with client.websocket_connect(URL, headers=HEADERS) as ws:
                call = Call(ws)
                call.attach()
                call.send("change_voice", voice_name="luna")
                self.assertEqual(call.until("voice_changed")["name"], "luna")


PUBLIC = "https://203.0.113.5:30155"
PUBLIC_WS = "wss://203.0.113.5:30155/v1/realtime?model=moss-live-1.1"
CODE = "ABCD-EFGH-JKMN-PQRS"


class EntranceCase(unittest.TestCase):
    """The HTTPS way in for phones: the page and a conversation for holders of the access code, nothing more."""

    def setUp(self):
        self.factory = Factory()
        self.folder = tempfile.TemporaryDirectory()
        authority = Path(self.folder.name) / "ca.crt"
        authority.write_bytes(b"-----BEGIN CERTIFICATE-----")
        entrance = live_public.Entrance(30155, 10100, PUBLIC, "203.0.113.5:30155", CODE, authority, authority, authority)
        self.app = live_gateway.create_app(AUTH, engine=self.factory, voices=VOICES, entrance=entrance)
        # The front door passes connections on from loopback, so the peer address says nothing about the visitor.
        self.phone = TestClient(self.app, base_url=PUBLIC, client=("127.0.0.1", 40000))
        self.phone.__enter__()
        self.desk = TestClient(self.app, base_url=ORIGIN, client=("127.0.0.1", 50000))
        self.browser = {"Origin": PUBLIC, "X-Local-Live": "1"}

    def tearDown(self):
        self.phone.__exit__(None, None, None)
        self.folder.cleanup()

    def ticket(self, code=CODE):
        return self.phone.post("/local/ticket", json={"code": code}, headers=self.browser)

    def test_serves_the_page_and_nothing_of_the_operator_api(self):
        self.assertEqual(self.phone.get("/").status_code, 200)
        self.assertIn("javascript", self.phone.get("/app.js").headers["content-type"])
        self.assertEqual(self.phone.get("/ca.crt").content, b"-----BEGIN CERTIFICATE-----")
        operator = {"Authorization": "Bearer " + AUTH}
        for method, path in (("GET", "/v1/health"), ("GET", "/v1/audio/voices"), ("POST", "/v1/files"), ("GET", "/local/instance")):
            self.assertEqual(self.phone.request(method, path, headers=operator).status_code, 404, path)
        with self.assertRaises(WebSocketDisconnect), self.phone.websocket_connect(PUBLIC_WS, headers=operator):
            pass  # the service credential opens nothing here

    def test_must_be_addressed_by_its_public_name(self):
        self.assertEqual(self.phone.get("/", headers={"Host": "evil.example"}).status_code, 403)
        # Naming the loopback address through the front door does not turn a visitor into a local user.
        self.assertEqual(self.phone.get("/", headers={"Host": "127.0.0.1:18770"}).status_code, 403)
        self.assertEqual(self.phone.post("/local/ticket", json={"code": CODE}, headers={**self.browser, "Origin": "https://evil.example"}).status_code, 403)
        # The access code is not a login for the loopback side either.
        local = {"Origin": ORIGIN, "X-Local-Live": "1", "Host": "127.0.0.1:18770"}
        self.assertEqual(self.desk.post("/local/ticket", json={"code": CODE}, headers=local).status_code, 403)

    def test_access_code_opens_a_conversation(self):
        self.assertEqual(self.ticket("WRONG-CODE-0000-0000").status_code, 403)
        self.assertEqual(self.ticket("").status_code, 403)
        granted = self.ticket(" abcd efgh-jkmn pqrs ")  # as typed on a phone
        self.assertEqual(granted.status_code, 200)
        self.assertIn("Secure", granted.headers["set-cookie"])
        self.assertEqual([voice["id"] for voice in granted.json()["voices"]], ["xiaoya", "luna"])
        ticket = granted.json()["ticket"]
        with self.phone.websocket_connect(PUBLIC_WS, headers={"Origin": PUBLIC}, subprotocols=["live-v1", "bearer." + ticket]) as ws:
            self.assertEqual(Call(ws).attach()["delegation"], "none")
        with self.assertRaises(WebSocketDisconnect), self.phone.websocket_connect(
            PUBLIC_WS, headers={"Origin": PUBLIC}, subprotocols=["live-v1", "bearer." + ticket]
        ):
            pass  # a ticket is used once
        again = self.ticket()
        self.assertNotIn("set-cookie", again.headers)  # the same phone keeps its identity

    def test_no_background_worker_for_visitors(self):
        ticket = self.ticket().json()["ticket"]
        with self.phone.websocket_connect(PUBLIC_WS, headers={"Origin": PUBLIC}, subprotocols=["live-v1", "bearer." + ticket]) as ws:
            ws.send_json({"action": "attach_session", "delegation": {"type": "server"}})
            self.assertEqual(json.loads(ws.receive()["text"])["data"]["error"]["code"], "delegation_unavailable")


class EntranceParts(unittest.IsolatedAsyncioTestCase):
    def test_access_code_is_created_once_and_forgiving_to_type(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "public.key"
            code = live_public.access_code(path)
            self.assertRegex(code, r"^[0-9A-HJKMNP-TV-Z]{4}(-[0-9A-HJKMNP-TV-Z]{4}){3}$")
            self.assertEqual(live_public.access_code(path), code)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(live_public.normalize(" ab1o-il0u "), "AB10110V")

    @unittest.skipUnless(shutil.which("openssl"), "openssl is not installed")
    def test_certificate_names_the_address_and_keeps_its_authority(self):
        with tempfile.TemporaryDirectory() as folder:
            chain, key, authority = live_public.certificate(folder, "203.0.113.5")
            trusted = ssl.create_default_context(cafile=str(authority))
            server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            server.load_cert_chain(chain, key)
            shown = subprocess.run(
                ["openssl", "x509", "-noout", "-ext", "subjectAltName,extendedKeyUsage", "-in", str(Path(folder) / "leaf.crt")],
                capture_output=True, text=True, check=True,
            ).stdout  # fmt: skip
            self.assertIn("IP Address:203.0.113.5", shown)
            self.assertIn("TLS Web Server Authentication", shown)
            self.assertGreaterEqual(len(trusted.get_ca_certs()), 1)
            before = (authority.read_bytes(), chain.read_bytes())
            live_public.certificate(folder, "203.0.113.5")
            self.assertEqual((authority.read_bytes(), chain.read_bytes()), before)  # nothing to renew
            live_public.certificate(folder, "phone.example")
            self.assertEqual(authority.read_bytes(), before[0])  # a phone that trusted the authority still does
            self.assertNotEqual(chain.read_bytes(), before[1])

    async def test_front_door_passes_tls_through_and_sends_plain_http_to_https(self):
        async def echo(reader, writer):
            writer.write(b"inner:" + await reader.read(100))
            await writer.drain()
            writer.close()

        inner = await asyncio.start_server(echo, "127.0.0.1", 0)
        door = await live_public.FrontDoor(0, inner.sockets[0].getsockname()[1], PUBLIC, host="127.0.0.1").start()
        port = door.server.sockets[0].getsockname()[1]
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(b"\x16\x03\x01hello")
            self.assertEqual(await reader.read(100), b"inner:\x16\x03\x01hello")
            writer.close()
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(b"GET /index.html?x=1 HTTP/1.1\r\nHost: whatever\r\n\r\n")
            answer = (await reader.read(400)).decode()
            self.assertTrue(answer.startswith("HTTP/1.1 301"))
            self.assertIn(f"Location: {PUBLIC}/index.html?x=1\r\n", answer)
            writer.close()
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(b"GET //evil.example/ HTTP/1.1\r\n\r\n")
            self.assertIn(f"Location: {PUBLIC}/\r\n", (await reader.read(400)).decode())  # never an open redirect
            writer.close()
        finally:
            await door.close()
            inner.close()


if __name__ == "__main__":
    unittest.main()
