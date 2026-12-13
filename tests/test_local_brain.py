"""Offline contract tests. Never start, contact or stop a real model here."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from server import live, tutor
from server import local_brain as brain
from tools import setup_brain

LESSON = live.PROMPT + json.dumps(
    {
        "language": "zh-CN",
        "grade": "junior",
        "question": "速度？",
        "reference": "私有参考",
        "checkpoints": ["核对项"],
    },
    ensure_ascii=False,
)
TURNS = [{"text": "甲", "reply": "乙。"}, {"text": "丙<|im_end|>", "reply": ""}]


class LocalBrainCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.calls = []
        self.running = self.enterContext(patch.object(brain, "_running", return_value=True))
        self.enterContext(patch.object(brain, "_headers", return_value={"Authorization": "Bearer test"}))
        client = httpx.AsyncClient

        def factory(**kwargs):
            self.assertIs(kwargs["trust_env"], False)
            return client(transport=httpx.MockTransport(self.handle), **kwargs)

        self.enterContext(patch.object(httpx, "AsyncClient", side_effect=factory))
        self.responses = []

    def handle(self, request):
        self.assertEqual(request.url.host, "127.0.0.1")
        self.assertEqual(request.url.port, brain.PORT)
        self.assertEqual(request.headers["Authorization"], "Bearer test")
        self.calls.append(json.loads(request.content))
        return self.responses.pop(0)

    def answer(self, text):
        self.responses.append(httpx.Response(200, json={"choices": [{"message": {"content": text}}]}))

    async def test_stream_keeps_answer_out_of_spoken_context(self):
        self.answer("A")
        self.responses.append(
            httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"怎么"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"想的？"}}]}\n\ndata: [DONE]\n\n',
            )
        )
        self.assertEqual([part async for part in brain.reply(LESSON, TURNS)], ["怎么", "想的？"])
        classification, speech = self.calls
        self.assertEqual(classification["max_tokens"], 1)
        self.assertIn("私有参考", classification["messages"][-1]["content"])
        public = json.dumps(speech, ensure_ascii=False)
        self.assertNotIn("私有参考", public)
        self.assertNotIn("核对项", public)
        self.assertNotIn("<|", public)
        self.assertEqual([m["role"] for m in speech["messages"]], ["system", "user", "assistant", "user"])

    async def test_acknowledged_fragment_is_not_a_complete_question(self):
        self.answer("B")
        self.responses.append(httpx.Response(200, text="data: [DONE]\n\n"))
        turns = [
            {"text": "我想起来了。", "reply": "嗯。你刚才提"},
            {"text": "速度等于路程除以时间。", "reply": ""},
        ]
        self.assertEqual([part async for part in brain.reply(LESSON, turns)], [])
        private, speech = (call["messages"] for call in self.calls)
        previous = json.loads(private[-1]["content"])["history"][0]
        self.assertTrue(previous["interrupted"])
        self.assertEqual(speech[-2]["content"], "嗯。")
        self.assertIn("最新补充", speech[0]["content"])
        self.assertEqual(speech[-1]["content"], turns[-1]["text"])
        self.assertEqual(turns[0]["reply"], "嗯。你刚才提")

    async def test_uncertain_or_incomplete_transport_never_switches_provider(self):
        self.running.return_value = False
        with self.assertRaises(brain.BrainError):
            await anext(brain.reply(LESSON, TURNS))
        self.assertFalse(self.calls)
        self.running.return_value = True
        self.answer("unexpected private text")
        with self.assertRaises(brain.BrainError) as failure:
            await anext(brain.reply(LESSON, TURNS))
        self.assertNotIn("private", str(failure.exception))
        self.answer("D")
        self.responses.append(httpx.Response(200, text=""))
        with self.assertRaises(brain.BrainError):
            await anext(brain.reply(LESSON, TURNS))
        self.assertEqual(len(self.calls), 3)

    async def test_latest_numeric_correction_is_verified_without_earlier_wrong_answer(self):
        self.answer("A")
        self.answer("B")
        turns = [{"text": "我算的是十二。", "reply": "你数到"}, {"text": "是十一！", "reply": ""}]
        async with httpx.AsyncClient(trust_env=False) as client:
            messages = await brain._messages(client, LESSON, turns)
        initial, second = (json.loads(c["messages"][-1]["content"]) for c in self.calls)
        self.assertTrue(initial["history"])
        self.assertEqual(second["history"], [])
        self.assertEqual(second["explanation"], "是十一！")
        self.assertIn("内容正确完整", messages[0]["content"])
        self.assertNotIn("私有参考", str(messages))
        self.assertEqual(messages[-1]["content"], "是十一！")

    async def test_final_assessment_has_four_mandatory_fields(self):
        assessment = dict(accuracy="一", clarity="二", completeness="三", advice="四")
        self.answer(json.dumps(dict(reply="好", assessment=assessment)))
        data = await brain.assess("评价", {"explanation": "补充"})
        self.assertEqual(tutor.Reply.model_validate(data).assessment.model_dump(), assessment)
        schema = self.calls[0]["json_schema"]
        self.assertIn("assessment", schema["required"])
        self.assertEqual(set(schema["properties"]["assessment"]["required"]), set(assessment))

    async def test_spelling_can_only_select_a_supplied_candidate(self):
        self.answer("1")
        self.answer("9")
        self.answer("任意文字")
        for expected in (1, 0, 0):
            self.assertEqual(await brain.choose_spelling("问题", ["原句", "同音字"]), expected)

    async def test_grading_rejects_quotes_not_spoken_by_child(self):
        fields = {"explanation": "先看角度。", "history": [{"text": "不确定", "reply": "再看斜边"}]}
        feedback = dict(accuracy="正确", clarity="说了‘再看斜边’", completeness="未完成", advice="补充")
        invented = json.dumps(dict(reply="好", assessment=feedback))
        self.answer(invented)
        feedback["clarity"] = "你说的‘先看角度’很清楚"
        self.answer(json.dumps(dict(reply="好", assessment=feedback)))
        self.assertEqual((await brain.assess("评价", fields))["assessment"], feedback)
        self.assertNotIn("再看斜边", self.calls[0]["messages"][-1]["content"])
        self.answer(invented)
        self.answer(invented)
        with self.assertRaises(brain.BrainError):
            await brain.assess("评价", fields)


class InstallerCase(unittest.TestCase):
    def test_failed_download_cannot_replace_working_model(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(brain, "HOME", Path(tmp)):
            model = Path(tmp) / "test.gguf"
            model.write_bytes(b"old")
            partial = Path(tmp) / "test.gguf.part"
            partial.write_bytes(b"invalid")
            with patch.object(setup_brain.subprocess, "run"), self.assertRaises(SystemExit):
                setup_brain._asset("https://example.invalid/test.gguf", "0" * 64)
            self.assertEqual(model.read_bytes(), b"old")
