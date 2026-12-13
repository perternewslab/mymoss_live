"""Local speech state machine tests. No microphone, model files or network required."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from server import live_terms, local_live

SPEECH = b"\x00\x08" * 512
QUIET = bytes(1024)


class LocalLiveCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.prompts = []

        async def generate(prompt, turns):
            self.prompts.append(turns)
            yield "你能告诉我"
            yield "是怎么想的吗？"

        self.audio = SimpleNamespace(
            transcribe=Mock(return_value="我来讲解。"),
            synthesize=Mock(return_value=b"\x02\x01" * (local_live.CHUNK * 2)),
        )
        self.conn = local_live.LocalConnection(
            "test", self.audio, SimpleNamespace(reply=generate), lambda block: float(any(block))
        )
        self.addAsyncCleanup(self.conn.close)

    async def until(self, action):
        async with asyncio.timeout(2):
            while True:
                event = await self.conn.recv()
                if isinstance(event, dict) and event["action"] == action:
                    return event["data"]

    async def test_silence_and_thinking_pause_do_not_trigger_playback(self):
        await self.conn.send(QUIET * 32)
        self.assertTrue(self.conn.events.empty())
        await self.conn.send(SPEECH * 7 + QUIET * 14)
        await self.until("input.speech.started")
        async with asyncio.timeout(2):
            await self.conn.listening.recognized.wait()
        self.assertEqual(self.conn.turns, [])
        self.assertTrue(self.conn.events.empty())
        self.audio.transcribe.return_value = "我来讲解。还要看角度。"
        await self.conn.send(SPEECH * 6 + QUIET * 21)
        await self.until("response.audio.context")
        self.assertEqual(self.conn.turns, [dict(text="我来讲解。还要看角度。", reply="")])
        await self.conn.finish()
        self.assertEqual(self.conn.turns[0]["reply"], "")

    async def test_interruption_preserves_only_confirmed_audio_and_finish_flushes_tail(self):
        await self.conn.send(SPEECH * 8 + QUIET * 20)
        chunk = await self.until("response.audio.context")
        pcm = await self.conn.recv()
        self.assertEqual(len(pcm), local_live.CHUNK)
        await self.conn.send({"action": "playback.chunk.completed", **chunk, "chunk_id": "stale"})
        self.assertEqual(self.conn.turns[0]["reply"], "")
        await self.conn.send({"action": "playback.chunk.completed", **chunk})
        prefix = self.conn.turns[0]["reply"]
        self.assertTrue(prefix and len(prefix) < 10)
        self.audio.transcribe.return_value = "等一下。"
        await self.conn.send(SPEECH * 24 + SPEECH[:188])
        self.assertEqual((await self.until("response.audio.stop"))["run_id"], chunk["run_id"])
        self.assertEqual((await self.until("response.interrupted"))["text"], prefix)
        await self.conn.finish()
        self.assertEqual(self.conn.turns[1], dict(text="等一下。", reply=""))
        self.assertEqual(self.conn.turns[0]["reply"], prefix)
        self.assertTrue(self.audio.transcribe.call_args.args[0].endswith(SPEECH * 6 + SPEECH[:188]))

    async def test_different_capture_frame_sizes_and_playback_clock(self):
        pcm = QUIET * 8 + SPEECH * 15 + QUIET * 25
        for offset in range(0, len(pcm), 640):
            await self.conn.send(pcm[offset : offset + 640])
        for _ in range(4):
            chunk = await self.until("response.audio.context")
            self.assertIsInstance(await self.conn.recv(), bytes)
            await self.conn.send(dict(action="playback.chunk.completed", **chunk))
        data = await self.until("response.audio.done")
        await self.conn.send(dict(action="playback.completed", **data))
        self.assertEqual((await self.until("response.ended"))["status"], "completed")
        self.assertEqual(self.conn.turns[0]["reply"], "你能告诉我是怎么想的吗？")
        self.assertIsNone(self.conn.speaking)
        self.assertEqual(self.conn.usage, dict(provider="local", audio_duration_ms=len(pcm) // 32))

    async def test_recognition_failure_is_sanitized(self):
        self.audio.transcribe.side_effect = RuntimeError("private prompt")
        with self.assertRaises(local_live.LocalError) as exc:
            await self.conn.send(SPEECH * 6 + QUIET * 24)
        self.assertNotIn("private", str(exc.exception))
        self.assertEqual(self.conn.turns, [])

    async def test_cancel_inflight_speech_releases_tasks(self):
        await self.conn.send(SPEECH * 6 + QUIET * 24)
        await self.until("response.audio.context")
        await self.conn.close()
        self.assertFalse(self.conn.tasks)

    async def test_listener_acknowledgement_keeps_playing_but_short_stop_cancels(self):
        await self.conn.send(SPEECH * 8 + QUIET * 20)
        chunk = await self.until("response.audio.context")
        self.audio.transcribe.return_value = "嗯嗯。"
        await self.conn.send(SPEECH * 8 + QUIET * 5)
        self.assertIsNotNone(self.conn.speaking)
        self.assertIsNone(self.conn.listening)
        await self.conn.send(SPEECH * 19 + QUIET * 3)
        self.assertIsNotNone(self.conn.speaking)
        self.assertIsNone(self.conn.listening)
        self.audio.transcribe.return_value = "停停！"
        await self.conn.send(SPEECH * 8 + QUIET * 4)
        self.assertEqual((await self.until("response.audio.stop"))["run_id"], chunk["run_id"])
        self.assertIsNotNone(self.conn.listening)

    async def test_incomplete_clause_keeps_the_microphone_through_a_pause(self):
        self.audio.transcribe.return_value = "因为。"
        await self.conn.send(SPEECH * 12 + QUIET * 10)
        async with asyncio.timeout(2):
            await self.conn.listening.recognized.wait()
        await self.conn.send(QUIET * 32)
        self.assertFalse(self.conn.turns)
        self.audio.transcribe.return_value = "因为它的角是直角。"
        await self.conn.send(SPEECH * 12 + QUIET * 20)
        await self.until("response.audio.context")
        self.assertEqual(len(self.conn.turns), 1)
        self.assertEqual(self.conn.turns[0]["text"], self.audio.transcribe.return_value)

    def test_homophone_candidates_preserve_math_and_require_context(self):
        syllables = {"鞋": "xie2", "斜": "xie2", "边": "bian1", "加": "jia1", "家": "jia1"}
        self.assertEqual(live_terms.variants("鞋边加三", "斜边乘三", syllables), ["鞋边加三", "斜边加三"])
        self.assertEqual(live_terms.variants("鞋", "斜边", syllables), ["鞋"])
        self.assertEqual(live_terms.variants("加三", "家三", syllables), ["加三"])
