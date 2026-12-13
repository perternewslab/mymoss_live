"""No devices, installed voices, API keys, downloads or model processes required."""

import asyncio
import json
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from tools import bench_live as bench

LOUD = b"\xff\x08" * 480
SILENT = bytes(len(LOUD))


def event(action, run="r", **fields):
    return {"action": action, "data": dict(turn_id="t", run_id=run, **fields)}


class BenchmarkCase(unittest.TestCase):
    def test_clock_ignores_subthreshold_audio_and_backchannels(self):
        player = bench.Player()
        player.receive(event("response.created", "bc", kind="backchannel"), 0)
        player.receive(event("response.audio.context", "bc", chunk_id="0"), 0)
        player.receive(LOUD, 0)
        player.receive(event("response.audio.context", chunk_id="1"), 0)
        player.receive(SILENT, 0)
        self.assertFalse(player.onsets)
        player.receive(event("response.audio.context", chunk_id="2"), 0)
        player.receive(SILENT + LOUD, 0)
        self.assertAlmostEqual(player.onsets["r"], 0.035)
        self.assertFalse(player.receipts)
        player.receive(event("response.audio.done"), 0)
        player.tick(0.03)
        self.assertEqual([r["chunk_id"] for r in player.receipts], ["0", "1"])
        self.assertTrue(player.playing("r", 0.04))
        player.tick(0.05)
        self.assertEqual(player.receipts[-2]["chunk_id"], "2")
        self.assertEqual(player.receipts[-1]["action"], "playback.completed")
        self.assertFalse(player.clips)

    def test_early_stop_cancels_queued_chunks_and_rejects_late_packets(self):
        player = bench.Player()
        for i in range(3):
            player.receive(event("response.audio.context", chunk_id=str(i)), 0)
            player.receive(LOUD * 10, 0)
        player.receive(event("response.audio.done"), 0.05)
        player.receive(event("response.audio.stop"), 0.14)
        player.receive(event("response.audio.context", chunk_id="late"), 0.2)
        player.receive(LOUD, 0.2)
        player.tick(1.0)
        self.assertEqual(player.receipts[0]["action"], "playback.chunk.completed")
        self.assertEqual(player.receipts[1]["action"], "playback.stopped")
        self.assertAlmostEqual(player.receipts[1]["played_audio_ms"], 35, delta=1)
        self.assertEqual(len(player.receipts), 2)
        self.assertFalse(player.completed)

    def test_input_trimming_and_cer(self):
        self.assertEqual(bench.trim(SILENT + LOUD + SILENT), LOUD)
        with self.assertRaises(ValueError):
            bench.trim(SILENT)
        self.assertEqual(bench.normalize("４. 两个  Apple。"), "四两个apple")
        self.assertEqual(bench.distance("我有三个苹果", "我有二苹果"), 2)

    def test_early_replies_and_failed_handshakes_are_not_fast_replies(self):
        row = dict(
            expected=["一个人"],
            turns=[{"text": "一", "reply": ""}, {"text": "个人", "reply": "好的"}],
            completed=True,
            latencies_ms=[1510],
            connect_ms=12,
        )
        early = {**row, "latencies_ms": [-500]}
        failed = dict(expected=["另一个"], turns=[], completed=False, latencies_ms=[], error="timeout")
        for result in (row, early, failed):
            bench.score(result)
        report = bench.summary([row, early, failed])
        self.assertEqual(report["passed"], 1)
        self.assertEqual(report["premature"], 1)
        self.assertEqual(report["handshake_failures"], 1)
        self.assertEqual(report["timed"], 1)
        self.assertEqual(report["p50_ms"], 1510)
        self.assertEqual(report["scored_chars"], 6)
        self.assertEqual(report["cer"], 0)

    def test_timing_improvement_cannot_hide_recognition_errors_or_incomplete_runs(self):
        base = dict(
            cases=len(bench.CASES),
            passed=len(bench.CASES),
            timed=8,
            utterances=8,
            stopped=2,
            interruptions=2,
            p50_ms=1000,
            p95_ms=2000,
            median_stop_ms=500,
            cer=0,
        )
        better = dict(base, p50_ms=500)
        self.assertEqual(bench.compare_metrics(base, better)["result"], "matched_or_better")
        self.assertEqual(bench.compare_metrics(base, dict(better, cer=0.02))["regressions"], ["cer"])
        self.assertEqual(bench.compare_metrics(base, dict(better, stopped=1))["result"], "incomplete")


class ReplayCase(unittest.IsolatedAsyncioTestCase):
    async def test_retry_skips_connected_calls_and_rejects_changed_recordings(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(bench, "ROOT", Path(directory)):
            cases = bench.HOLDOUT
            for case in cases:
                for line in case.lines:
                    bench.path_for(case.voice, line).write_bytes(LOUD)
            rows = [
                dict(
                    case=c.name,
                    expected=c.lines,
                    turns=[],
                    completed=False,
                    latencies_ms=[],
                    error="TimeoutError" if i == 0 else "concurrency_limit_exceeded",
                )
                for i, c in enumerate(cases)
            ]
            rows[0]["connect_ms"] = 55
            for row in rows:
                bench.score(row)
            with (
                patch.object(bench, "measure", AsyncMock(side_effect=[rows[0], rows[1], rows[1]])) as mocked,
                patch("builtins.print"),
            ):
                await bench.run("moss", cases=cases)
                await bench.run("moss", retry_handshakes=True, cases=cases)
                self.assertEqual(
                    [call.args[1] for call in mocked.await_args_list], [cases[0], cases[1], cases[1]]
                )
                self.assertFalse(bench.result_path("moss", bench.CASES).exists())
                report = json.loads(bench.result_path("moss", cases).read_text(encoding="utf-8"))
                self.assertEqual(report["summary"]["handshake_failures"], 2)
                bench.path_for(cases[0].voice, cases[0].lines[0]).write_bytes(SILENT)
                with self.assertRaisesRegex(ValueError, "Inputs changed"):
                    await bench.run("moss", retry_handshakes=True, cases=cases)

    async def test_full_duplex_silence_receipts_and_shutdown(self):
        incoming = asyncio.Queue()
        sent = []

        async def send(frame):
            sent.append(frame)
            if isinstance(frame, bytes) and any(frame):
                incoming.put_nowait(event("response.audio.context", chunk_id="0"))
                incoming.put_nowait(LOUD * 15)
                incoming.put_nowait(event("response.audio.done"))

        async def finish():
            sent.append("finish")

        @asynccontextmanager
        async def open_live(prompt):
            self.assertIn("小芽", prompt)
            yield SimpleNamespace(
                send=send,
                recv=incoming.get,
                finish=finish,
                usage={},
                turns=[{"text": "讲题", "reply": "我听懂了。"}],
            )

        row = await bench.measure(
            SimpleNamespace(open_live=open_live), bench.Case("test", "问题", "答案", ("讲题",)), [LOUD[:640]]
        )
        self.assertTrue(row["success"])
        self.assertEqual(row["errors"], 0)
        self.assertGreater(sent.count(bytes(640)), 12)
        self.assertEqual(sent[-1], "finish")
        self.assertEqual(
            [msg["action"] for msg in sent if isinstance(msg, dict)],
            ["playback.chunk.completed", "playback.completed"],
        )

    async def test_connection_exception_cannot_expose_credential(self):
        @asynccontextmanager
        async def open_live(_prompt):
            raise OSError("SECRET")
            yield

        row = await bench.measure(SimpleNamespace(open_live=open_live), bench.CASES[0], [])
        self.assertNotIn("SECRET", str(row))
        self.assertFalse(row["success"])
        self.assertEqual(row["error"], "OSError")
