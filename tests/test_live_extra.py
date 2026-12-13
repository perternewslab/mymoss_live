"""Protocol safety, tool revisions, response context and timing. No models or network."""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from server import companion, live_tools
from server.live_sessions import Invalid
from tests.test_bench_live import LOUD, event


class RevisionTest(unittest.IsolatedAsyncioTestCase):
    async def test_revise_cancel_and_invalid_effect(self):
        tools = live_tools.LiveTools()
        schema = dict(type="object", properties={"count": {"type": "integer"}}, required=["count"])
        lookup = dict(
            type="function",
            name="lookup",
            description="测试",
            parameters=schema,
            execution_mode="async_query",
            read_only=True,
        )
        with self.assertRaises(Invalid):
            tools.register([{**lookup, "execution_mode": "async_effect"}])
        tools.register([lookup])
        with patch.object(live_tools, "_select", AsyncMock(return_value=("lookup", {"count": 2}))):
            call = await tools.choose("查两个")
        first = call.key
        revise = dict(action="session.tool_task.revise", task_id=call.task, expected_revision=1)
        for args in ({"count": True}, {"unexpected": 1}, {}):
            with self.assertRaises(Invalid):
                tools.receive(dict(revise, arguments=args))
        changed = tools.receive(dict(revise, arguments={"count": 3}))
        self.assertEqual(changed[0]["data"]["revision"], 2)
        self.assertNotEqual(first, call.key)
        with self.assertRaises(Invalid):
            tools.receive(dict(action="conversation.item.create", item=dict(call_id=first, output="late")))
        cancel = dict(action="session.tool_task.cancel", task_id=call.task, expected_revision=2)
        tools.receive(cancel)
        with self.assertRaises(Invalid):
            tools.receive(cancel)
        self.assertEqual(tools.pending, {})

    async def test_current_ui_message_keeps_both_the_opening_question_and_the_last_detail(self):
        history = [{"text": "请告诉我标题。" + "纸" * 1800 + "结尾", "reply": ""}]
        instance = companion.Companion("role", None, None, None)
        instance.set_scenario("cautious")
        self.assertGreaterEqual(instance.endpoint * 32, 1500)

        async def stream(client, messages):
            self.assertEqual(messages[-1]["content"], history[0]["text"])
            yield "好的。"

        with patch.object(companion.brain, "stream", stream):
            actual = instance._generate(SimpleNamespace(), history, None, None, None)
            self.assertEqual([p async for p in actual], ["好的。"])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "optional audio dependencies")
class TraceTest(unittest.TestCase):
    def test_canceled_before_first_sound_and_partial_stop(self):
        from tools.retest_live import Trace

        player = Trace()
        player.receive(event("response.audio.context", chunk_id="1"), 0)
        player.receive(LOUD, 0)
        player.receive(event("response.audio.stop"), 0.002)
        self.assertFalse(player.heard(0.04))
        self.assertFalse(player.waveform(0.04, 0).any())
        player.receive(event("response.audio.context", "b", chunk_id="2"), 0.1)
        player.receive(LOUD * 10, 0.1)
        player.receive(event("response.audio.stop", "b"), 0.12)
        self.assertAlmostEqual(player.heard(0.2)[-1][2], 0.12)
        self.assertEqual((player.waveform(0.2, 0) != 0).sum(), 720)

    def test_completed_tail_timeout_cannot_hide_a_missing_stop_or_early_reply(self):
        from tools.score_retest import pass_case, text_score

        base = dict(
            case="legs",
            error="response_timeout",
            ended=True,
            runs=2,
            overlap=True,
            turns=[{"reply": "回答"}],
            early=False,
            stop_ms=500,
        )
        self.assertTrue(pass_case(base))
        self.assertFalse(pass_case(dict(base, ended=False)))
        self.assertFalse(pass_case(dict(base, early=True)))
        self.assertFalse(pass_case(dict(base, error="connection_error")))
        del base["stop_ms"]
        self.assertFalse(pass_case(base))
        self.assertEqual(text_score("六十", "60")[2], 0)
