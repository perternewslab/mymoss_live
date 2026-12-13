"""Model-free building blocks: phrase segmentation, lexical cues, codecs, tools, media and prompts."""

import asyncio
import struct
import unittest
from io import BytesIO
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from server import codecs, live_media, live_tools
from server.config import Settings
from server.engine import brain as brains
from server.engine import context, prompts
from server.engine.reply import join
from server.engine.text import (
    Phraser,
    clean_for_speech,
    declines,
    detect_language,
    echo_ratio,
    ends_incomplete,
    has_stop_cue,
    is_backchannel,
    is_pure_stop,
    needs_fresh,
    spoken_language,
    spoken_length,
)
from server.live_sessions import History, Invalid, Preferences, Sessions, Store


def phrases(text, step=3, **options):
    phraser, out = Phraser(**options), []
    for index in range(0, len(text), step):
        out += phraser.feed(text[index : index + step])
    return out + phraser.flush()


class Text(unittest.TestCase):
    def test_first_phrase_is_short_and_nothing_is_lost(self):
        text = "你好呀！我挺好的，随时都能帮你干活。你呢，今天有什么想聊的吗？"
        for step in (1, 2, 5, 50):
            parts = phrases(text, step)
            self.assertEqual("".join(parts), text)
            self.assertEqual(parts[0], "你好呀！")

    def test_numbers_abbreviations_and_addresses_stay_whole(self):
        self.assertEqual(phrases("圆周率大约是3.14159，一般取3.14。")[0], "圆周率大约是3.14159，")
        english = phrases("It has 2.1 million people, e.g. in the city. Dr. Smith said so at 10:30 a.m. today... Right?", 1)
        self.assertEqual(english[:2], ["It has 2.1 million people,", "e.g. in the city."])
        self.assertIn("Dr. Smith said so at 10:30 a.m. today...", english)
        self.assertNotIn("http", " ".join(phrases("详见 https://example.com/a?b=1 。好的。")))

    def test_markup_and_reasoning_are_never_spoken(self):
        self.assertEqual(phrases("<think>用户在问好</think>**好的**，我们开始吧。"), ["好的，我们开始吧。"])
        self.assertEqual(clean_for_speech("# 标题\n- `代码` 😀"), " 标题\n- 代码 ")
        self.assertEqual(join("Sure!", "The answer"), "Sure! The answer")
        self.assertEqual(join("好的，", "我们开始"), "好的，我们开始")

    def test_long_text_without_punctuation_is_still_cut(self):
        parts = phrases("这是一段没有任何标点符号的很长很长的文字我们需要在合适的位置把它切开否则合成器会等太久才能开始说话")
        self.assertGreater(len(parts), 1)
        self.assertLessEqual(spoken_length(parts[0]), 17)

    def test_listener_feedback_versus_requests_for_the_floor(self):
        for text in ("嗯。", "嗯嗯", "对对对", "好的好的", "Uh-huh.", "Okay.", "yeah yeah", "I see.", "", "哈哈哈"):
            self.assertTrue(is_backchannel(text), text)
        for text in ("等一下", "今天星期几", "嗯，那火星呢", "不对"):
            self.assertFalse(is_backchannel(text), text)
        for text in ("等一下，我想问", "不对不对", "Wait, stop.", "sorry to interrupt"):
            self.assertTrue(has_stop_cue(text), text)
        self.assertTrue(is_pure_stop("停，停一下。"))
        self.assertTrue(is_pure_stop("Wait, stop."))
        self.assertFalse(is_pure_stop("等一下，今天星期几"))

    def test_echo_language_and_incompleteness(self):
        saying = "好的，太阳系一共有八大行星，从内到外分别是水星金星"
        self.assertGreater(echo_ratio("太阳系有八大行星", saying), 0.6)
        self.assertEqual(echo_ratio("等一下我想问个问题", saying), 0.0)
        cases = {"你好世界": "zh", "Hello there": "en", "こんにちは世界": "ja", "안녕하세요": "ko", "Привет": "ru",
                 "Γειά σου": "el", "用Python写个hello world": "zh"}  # fmt: skip
        for text, code in cases.items():
            self.assertEqual(detect_language(text), code, text)
        self.assertTrue(ends_incomplete("三角形的面积等于"))
        self.assertFalse(ends_incomplete("北京到上海要多久？"))

    def test_language_label_is_checked_against_the_script(self):
        cases = [
            ("zh", "Which is heavier, a kilogram of feathers or a kilogram of iron?", "en"),  # early wrong guess
            ("en", "今天星期几？", "zh"),
            ("zh", "OK。", "zh"),  # one borrowed word does not switch the conversation to English
            ("de", "Wie spät ist es jetzt?", "de"),  # Latin-script languages need the recognizer's label
            ("yue", "你食咗饭未呀？", "yue"),
            ("ja", "了解。", "ja"),
            ("zh", "こんにちは、元気ですか", "ja"),
            ("", "Hello there, how are you?", "en"),
            ("ko", "", "ko"),
        ]
        for label, text, expected in cases:
            self.assertEqual(spoken_language(label, text), expected, (label, text))
        # Too short to tell Spanish from English: the turn stays in the language of the conversation.
        self.assertEqual(spoken_language("es", "Yes, please.", previous="en"), "en")
        self.assertEqual(spoken_language("pt", "Hey Tom, can you pass me the salt?", previous="en"), "pt")
        self.assertEqual(spoken_language("es", "Sí, gracias.", previous=""), "es")
        self.assertEqual(spoken_language("zh", "What time does the next train leave?", previous="de"), "de")

    def test_questions_about_the_present_and_refusals_are_recognised(self):
        for text in ("帮我查一下上海明天的天气", "今天金价多少", "现在美元兑人民币是多少", "What's the latest news?"):
            self.assertTrue(needs_fresh(text), text)
        for text in ("你好，今天过得怎么样？", "你最近在忙什么呀", "我今天心情不太好，怎么办", "给我讲个笑话吧"):
            self.assertFalse(needs_fresh(text), text)
        for text in ("转接", "我没法联网查实时信息", "Sorry, I don't have access to that."):
            self.assertTrue(declines(text), text)
        self.assertFalse(declines("好呀，我们聊点别的。"))


class Codecs(unittest.TestCase):
    def test_packet_table_round_trip_and_rejection(self):
        packets = [b"a", b"", b"xyz" * 40]
        self.assertEqual(codecs.unpack_table(codecs.pack_table(packets)), packets)
        for bad in (b"MLD1", b"XXXX\x00\x00", b"MLD1\x02\x00\x00\x01a"):
            with self.assertRaises(ValueError):
                codecs.unpack_table(bad)

    def test_negotiation_limits(self):
        self.assertTrue(codecs.Output.parse({}).standard)
        self.assertEqual(codecs.Output.parse({"sample_rate": 16000}).describe()["sample_rate"], 16000)
        for spec in ({"sample_rate": 44100}, {"format": "flac"}, {"format": "pcm16", "bitrate": 64000}, {"unknown": 1}):
            with self.assertRaises(Invalid):
                codecs.Output.parse(spec)
        with self.assertRaises(Invalid):
            codecs.Input.parse({"format": "pcm16", "sample_rate": 8000})

    def test_pcm_resampling_keeps_duration(self):
        output = codecs.Output.parse({"sample_rate": 16000})
        output.begin("r")
        total = sum(len(output.encode("r", bytes(7680))) for _ in range(10))
        self.assertAlmostEqual(total / 2 / 16000, 0.8, delta=0.05)

    @unittest.skipUnless("mp3" in codecs.Output.available(), "PyAV with libmp3lame is not installed")
    def test_mp3_frames_and_tail(self):
        output = codecs.Output.parse({"format": "mp3", "sample_rate": 24000, "bitrate": 32000})
        output.begin("r")
        body = b"".join(output.encode("r", bytes(7680)) for _ in range(20))
        tail = output.finish("r")
        self.assertGreater(len(body) + len(tail), 1000)
        self.assertEqual((body + tail)[0], 0xFF)  # MPEG frame sync
        self.assertEqual(output.describe()["framing"], "mpeg-frames")


class Tools(unittest.TestCase):
    def setUp(self):
        self.tools = live_tools.LiveTools()
        self.query = {"type": "function", "name": "lookup", "description": "查库存", "execution_mode": "async_query", "read_only": True,
                      "parameters": {"type": "object", "properties": {"sku": {"type": "string"}}, "required": ["sku"]}}  # fmt: skip
        self.tools.register([self.query, {"type": "function", "name": "open_page", "description": "打开页面"}])

    def test_definitions_are_validated(self):
        for bad in (
            [{"type": "function", "name": "1bad", "description": "x"}],
            [{"type": "function", "name": "a", "description": ""}],
            [{"type": "function", "name": "a", "description": "x", "execution_mode": "async_query", "read_only": False}],
            [{"type": "function", "name": "a", "description": "x"}, {"type": "function", "name": "a", "description": "y"}],
            [{"type": "function", "name": "a", "description": "x", "parameters": {"type": "array"}}],
        ):
            with self.assertRaises(Invalid):
                live_tools.LiveTools().register(bad)
        self.assertEqual(len(live_tools.LiveTools().catalog), 0)

    def test_arguments_must_fit_the_definition(self):
        self.assertIsNone(self.tools.propose("lookup", {}))
        self.assertIsNone(self.tools.propose("lookup", {"sku": 5}))
        self.assertIsNone(self.tools.propose("missing", {}))
        call = self.tools.propose("lookup", {"sku": "A-1"}, owner="3")
        first, summary = call.events()
        self.assertEqual(first["data"]["execution_mode"], "async_query")
        self.assertEqual(summary["data"]["response"]["output"][0]["call_id"], call.key)

    def test_async_task_revision_cancel_and_single_delivery(self):
        call = self.tools.propose("lookup", {"sku": "A-1"})
        stale = {"action": "session.tool_task.revise", "task_id": call.task, "expected_revision": 7, "arguments": {"sku": "B"}}
        with self.assertRaises(Invalid) as caught:
            self.tools.receive(stale)
        self.assertEqual(caught.exception.code, "tool_task_conflict")
        old_key = call.key
        events = self.tools.receive({**stale, "expected_revision": 1})
        self.assertEqual([e["action"] for e in events][:2], ["session.tool_task.updated", "response.function_call.cancel_requested"])
        self.assertEqual(events[1]["data"]["call_id"], old_key)
        self.assertEqual((call.revision, call.args), (2, {"sku": "B"}))
        late = {"action": "conversation.item.create", "item": {"type": "function_call_output", "call_id": old_key, "output": "old"}}
        with self.assertRaises(Invalid) as caught:
            self.tools.receive(late)
        self.assertEqual(caught.exception.code, "unknown_call_id")
        self.tools.receive({"action": "conversation.item.create", "item": {"type": "function_call_output", "call_id": call.key, "output": {"stock": 8}}})
        rows = self.tools.take([call.key])
        self.assertEqual(rows[0]["result"], '{"stock":8}')
        with self.assertRaises(Invalid):
            self.tools.take([call.key])
        gone = {"action": "session.tool_task.cancel", "task_id": call.task, "expected_revision": 2}
        with self.assertRaises(Invalid) as caught:
            self.tools.receive(gone)
        self.assertEqual(caught.exception.code, "unknown_tool_task")


class Media(unittest.TestCase):
    def test_images_are_reencoded_and_bounded(self):
        from PIL import Image

        buffer = BytesIO()
        Image.new("RGBA", (300, 200), (255, 0, 0, 128)).save(buffer, "PNG")
        jpeg = live_media.normalize_frame(buffer.getvalue(), attachment_format="PNG")
        self.assertEqual(jpeg[:2], b"\xff\xd8")
        for bad in (b"", b"not an image", buffer.getvalue()[:40]):
            with self.assertRaises(live_media.MediaError):
                live_media.normalize_frame(bad, attachment_format="PNG")

    @unittest.skipUnless("vp8" in live_media.available_codecs(), "PyAV with VP8 is not installed")
    def test_video_stream_is_decoded_and_sampled(self):
        import av
        import numpy as np

        encoder = av.CodecContext.create("libvpx", "w")
        encoder.width, encoder.height, encoder.pix_fmt = 160, 120, "yuv420p"
        encoder.framerate, encoder.bit_rate = 5, 200000
        encoder.options = {"deadline": "realtime", "lag-in-frames": "0"}
        packets = []
        for index in range(6):
            pixels = np.full((120, 160, 3), (index * 40, 30, 200 - index * 30), np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, "rgb24").reformat(format="yuv420p")
            frame.pts = index
            packets += [(index, p.is_keyframe, bytes(p)) for p in encoder.encode(frame)]
        packets += [(6 + i, p.is_keyframe, bytes(p)) for i, p in enumerate(encoder.encode(None))]
        self.assertTrue(packets and packets[0][1])

        async def run():
            media = live_media.LiveMedia()
            configure = {"action": "media.configure", "video": {"stream": {"codecs": ["h265", "vp8"]}, "interval_ms": 200}}
            self.assertEqual((await media.handle(configure))[0]["data"]["video"]["stream"]["codec"], "vp8")
            self.assertEqual(await media.handle({"action": "video.state", "source": "camera", "enabled": True}), [])
            self.assertFalse(media.has_frames)
            for index, key, payload in packets:
                head = struct.pack("<BQB", 5, index * 3200 + 1, 1 if key else 0)  # capture time in 16 kHz samples
                self.assertEqual(await media.handle(head + payload), [])
            self.assertTrue(media.has_frames)
            frames, label = media.latest(history=3)
            self.assertEqual(label, "摄像头")
            self.assertTrue(1 <= len(frames) <= 3 and all(f[:2] == b"\xff\xd8" for f in frames))
            wrong = await media.handle(struct.pack("<BQB", 6, 1, 1) + packets[0][2])  # screen is not enabled
            self.assertEqual(wrong[0]["action"], "error")
            await media.handle({"action": "video.state", "source": "camera", "enabled": False})
            self.assertFalse(media.has_frames)

        asyncio.run(run())


class Prompts(unittest.TestCase):
    def test_system_message_is_stable_and_context_travels_in_a_note(self):
        history = History(user="")
        prefs = Preferences.model_validate({"persona": {"name": "小安", "prompt": "你是小安。"}, "instructions": "只说一句话。"})
        history.write("user", "你好")
        history.write("assistant", "你好呀，今天", status="incomplete")
        first = context.build(history, prefs, user_text="现在几点？", language="zh")
        second = context.build(history, prefs, user_text="今天几号？", language="en", facts="订单已发货")
        self.assertEqual(first[0], second[0])  # byte-identical system prompt keeps the model's cache warm
        self.assertIn("你是小安。", first[0]["content"])
        self.assertIn("只说一句话。", first[0]["content"])
        self.assertTrue(first[2]["content"].endswith("（被打断）"))
        note = second[-2]["content"]
        self.assertTrue(note.startswith(context.NOTE))
        self.assertIn("订单已发货", note)
        self.assertIn("English", note)
        self.assertEqual(second[-1], {"role": "user", "content": "今天几号？"})

    def test_chat_only_prompt_has_no_clock_and_no_empty_message(self):
        history = History(user="")
        chat = context.build(history, Preferences(), user_text="你好呀", offline=True)
        self.assertEqual([m["role"] for m in chat], ["system", "user"])  # nothing to note: no note at all
        self.assertIn(prompts.ESCALATE, chat[0]["content"])
        spoken = context.build(history, Preferences(), user_text="你好呀", offline=True, language="zh")
        self.assertNotIn("当前时间", spoken[1]["content"])
        self.assertIn("当前时间", context.build(history, Preferences(), user_text="几点了？")[1]["content"])
        seen = context.build(history, Preferences(), task="说说你看到了什么", images=[b"jpeg"], vision_source="摄像头")
        self.assertEqual(seen[-1]["content"][0]["type"], "image_url")

    def test_long_history_keeps_its_beginning_between_turns(self):
        history = History(user="")
        starts, sizes = [], []
        for turn in range(120):
            history.write("user", f"第{turn}个问题，" + "问" * 60)
            history.write("assistant", f"第{turn}个回答，" + "答" * 90)
            rows = context.history_messages(history)
            starts.append(rows[0]["content"][:8])
            sizes.append((len(rows), sum(len(row["content"]) for row in rows)))
        self.assertTrue(all(count <= context.HISTORY_ITEMS and chars <= context.HISTORY_CHARS for count, chars in sizes))
        self.assertEqual(rows[-1]["content"][:6], "第119个回")
        # The prompt prefix changes only when the window restarts, not on every turn: caches keep hitting.
        changes = sum(a != b for a, b in zip(starts, starts[1:], strict=False))
        self.assertLessEqual(changes, 12)
        self.assertGreaterEqual(changes, 3)
        longest = max(len(list(group)) for _, group in groupby(starts[40:]))
        self.assertGreaterEqual(longest, 8)

    def test_summary_follows_the_user_across_calls_and_restarts(self):
        with TemporaryDirectory() as folder:
            store = Store(Path(folder) / "memory.json")
            sessions = Sessions(store)
            first = sessions.attach("u1", {"action": "attach_session", "memory_scope": "user"})
            first.write("user", "我叫小林。")
            first.summary = "用户叫小林。"
            sessions.release(first)
            second = sessions.attach("u1", {"action": "attach_session", "memory_scope": "user"})
            self.assertEqual((second.summary, len(second.items)), ("用户叫小林。", 1))
            second.summary = "用户叫小林，喜欢爬山。"
            second.touch()
            sessions.release(second)
            third = Sessions(store).attach("u1", {"action": "attach_session", "memory_scope": "user"})  # after a restart
            self.assertEqual(third.summary, "用户叫小林，喜欢爬山。")
            sessions = Sessions(store)
            fourth = sessions.attach("u1", {"action": "attach_session", "memory_scope": "user"})
            sessions.clear(fourth)
            self.assertEqual((fourth.summary, len(fourth.items)), ("", 0))
            self.assertNotIn("小林", store.path.read_text("utf-8"))

    def test_local_mode_has_no_hosted_models_and_no_search(self):
        common = dict(asr_url="", tts_url="", local_url="http://127.0.0.1:1/v1", local_model="front",
                      cloud_url="https://example.invalid", cloud_key="key", cloud_model="m", deep_model="d")  # fmt: skip
        offline = brains.from_settings(Settings(front="local", search=False, **common))
        self.assertEqual((offline.cloud, offline.deep), (None, None))
        hybrid = brains.from_settings(Settings(front="hybrid", search=True, **common))
        self.assertEqual((hybrid.cloud.name, hybrid.deep.name), ("cloud", "deep"))

    def test_reply_language_rules(self):
        self.assertIn("日本語", prompts.turn_language("ja", "zh"))
        self.assertIn("English", prompts.turn_language("auto", "en"))
        self.assertEqual(prompts.turn_language(None, ""), "")
        with self.assertRaises(Invalid):
            Preferences().updated({"reply_language": "zh-CN"})
        self.assertEqual(Preferences().updated({"reply_language": "ms"}).reply_language, "ms")


if __name__ == "__main__":
    unittest.main()
