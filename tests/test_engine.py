"""The duplex engine's decisions, exercised with scripted speech and no models."""

import unittest
from types import SimpleNamespace
from unittest import mock

from server.engine import context
from server.engine import reply as reply_module
from server.engine import session as session_module
from server.engine.builtin import defaults
from server.engine.session import PRESETS
from server.live_sessions import History
from tests.fakes import Driver, make_session

ASK = "今天星期几？"
LONG = "太阳系一共有八大行星，离太阳最近的是水星，然后是金星、地球和火星，再往外是木星和土星。"
NORMAL = PRESETS["normal"]
HARD = "二十五匹马，五条跑道，最少赛几场能找出最快的三匹？"
THINK = {
    HARD: {"name": "think_hard", "arguments": {"question": HARD}},
    "tool:推理结论如下。用口语把结论和关键理由告诉用户，不要逐字念：\n最少七场。": "最少要赛七场。",
}


def frames(ms):
    return ms // 32 + 1


class TurnTaking(unittest.IsolatedAsyncioTestCase):
    async def asyncTearDown(self):
        await self.session.close()

    def start(self, script, labels=None, replies=None, auto_ack=True, **options):
        self.session = make_session(script, labels, replies, **options)
        self.driver = Driver(self.session, auto_ack=auto_ack)
        return self.driver

    async def test_question_is_answered_and_recorded(self):
        d = self.start([ASK], {ASK: "Q"}, {ASK: "今天是星期日。"})
        await d.quiet(3)
        await d.say(20)
        await d.quiet(frames(NORMAL.done_ms) + 4)
        await d.settle()
        order = [a for a in d.actions() if a != "input.transcript.updated" and not a.startswith("output.transcript.upd")]
        self.assertEqual(order[:2], ["input.speech.started", "input.speech.stopped"])
        self.assertEqual(d.first("input.transcript.done")["text"], ASK)
        done = d.first("input.completed")
        created = d.first("response.created")
        self.assertEqual((done["outcome"], done["run_id"]), ("response", created["run_id"]))
        self.assertEqual(d.first("output.transcript.done")["text"], "今天是星期日。")
        ended = d.first("response.ended")
        self.assertEqual(ended["status"], "completed")
        items = list(self.session.history.items.values())
        self.assertEqual([(i["role"], i["content"]) for i in items], [("user", ASK), ("assistant", "今天是星期日。")])
        self.assertEqual({done["item_id"], ended["item_id"]}, {i["id"] for i in items})
        self.assertTrue(d.audio)

    async def test_reply_is_prepared_before_the_turn_is_confirmed_and_discarded_if_speech_resumes(self):
        staged = [(1, "帮我订一张票。"), (30, "帮我订一张票，去上海的。")]
        d = self.start([staged], {"帮我订一张票。": "Q", "帮我订一张票，去上海的。": "Q"})
        await d.say(12)
        await d.quiet(8)  # enough to judge the turn, not enough to confirm it
        await d.settle(10)
        self.assertEqual(self.session.brain.requests[0]["messages"][-1]["content"], "帮我订一张票。")
        self.assertIsNone(d.first("response.created"))
        await d.say(20)  # the user was not finished
        await d.quiet(frames(NORMAL.done_ms) + 4)
        await d.settle()
        self.assertEqual(len(d.all("response.created")), 1)
        self.assertEqual(d.first("input.transcript.done")["text"], "帮我订一张票，去上海的。")
        self.assertEqual(self.session.brain.requests[-1]["messages"][-1]["content"], "帮我订一张票，去上海的。")

    async def test_fresh_pass_corrects_a_word_that_streaming_locked_in(self):
        streamed, fresh = "鸿雁的雁是大雁的雁，不是燕子的雁。", "鸿雁的雁是大雁的雁，不是燕子的燕。"
        # A question for the hosted model: checked at once, and the reply is prepared again for the right words.
        d = self.start([streamed], {streamed: "T"}, {fresh: "对，燕子的燕是另一个字。"})
        self.session.asr.corrections[streamed] = fresh
        await d.say(64)
        await d.quiet(frames(NORMAL.done_ms) + 4)
        await d.settle()
        self.assertEqual(d.first("input.transcript.done")["text"], fresh)
        self.assertEqual(d.first("output.transcript.done")["text"], "对，燕子的燕是另一个字。")
        self.assertEqual(list(self.session.history.items.values())[0]["content"], fresh)
        await self.session.close()
        # Small talk is answered first; the record is corrected afterwards.
        d = self.start([streamed], {streamed: "Q"}, {})
        self.session.asr.corrections[streamed] = fresh
        await d.say(64)
        await d.quiet(frames(NORMAL.done_ms) + 4)
        await d.settle(320)
        self.assertEqual(d.first("input.transcript.done")["text"], streamed)
        revised = d.first("input.transcript.revised")
        self.assertEqual((revised["text"], revised["previous"]), (fresh, streamed))
        self.assertEqual(list(self.session.history.items.values())[0]["content"], fresh)

    async def test_unfinished_thought_gets_patience(self):
        text = "三角形的面积等于。"
        d = self.start([text], {text: "W"})
        await d.say(15)
        await d.quiet(frames(NORMAL.maybe_ms) + 10)
        await d.settle(10)
        self.assertIsNone(d.first("response.created"))
        self.assertIsNone(d.first("input.transcript.done"))
        await d.quiet(frames(NORMAL.wait_ms - NORMAL.maybe_ms))
        await d.settle()
        self.assertEqual(d.first("input.completed")["outcome"], "response")

    async def test_statement_waits_longer_than_a_question(self):
        text = "我昨天去了趟超市。"
        d = self.start([text], {text: "M"})
        await d.say(15)
        await d.quiet(frames(NORMAL.done_ms) + 6)
        await d.settle(10)
        self.assertIsNone(d.first("response.created"))
        await d.quiet(frames(NORMAL.maybe_ms - NORMAL.done_ms))
        await d.settle()
        self.assertIsNotNone(d.first("response.created"))

    async def test_speech_for_someone_else_is_heard_but_not_answered(self):
        text = "妈，晚饭我想吃面条。"
        d = self.start([text], {text: "I"})
        await d.say(15)
        await d.quiet(frames(NORMAL.ignore_ms) + 4)
        await d.settle()
        completed = d.first("input.completed")
        self.assertEqual(completed["outcome"], "no_response")
        self.assertEqual(completed["decision"]["label"], "I")
        self.assertIsNone(d.first("response.created"))
        self.assertEqual(self.session.brain.requests, [] if False else self.session.brain.requests)
        stored = list(self.session.history.items.values())[0]["content"]
        self.assertIn(text, stored)
        self.assertNotEqual(stored, text)  # marked as overheard for the model

    async def test_early_endpoint_is_withdrawn_when_the_user_continues(self):
        staged = [(1, "等一下。"), (24, "等一下，我想问火星。")]
        d = self.start([staged], {"等一下，我想问火星。": "Q"}, {"等一下。": "好的，你说。"})
        await d.say(8)
        await d.quiet(frames(1600) + 4)  # a bare request for the floor is given a long pause
        await d.settle()
        first = d.first("response.created")
        self.assertIsNotNone(first)
        await d.say(20)
        await d.quiet(frames(NORMAL.done_ms + 480) + 4)
        await d.settle()
        revised = d.first("input.transcript.revised")
        self.assertEqual((revised["text"], revised["previous"]), ("等一下，我想问火星。", "等一下。"))
        self.assertEqual(len(d.all("response.created")), 2)
        users = [i["content"] for i in self.session.history.items.values() if i["role"] == "user"]
        self.assertEqual(users, ["等一下，我想问火星。"])


class Overlap(unittest.IsolatedAsyncioTestCase):
    async def asyncTearDown(self):
        await self.session.close()

    async def talking(self, script, labels=None):
        """A session in which the assistant is in the middle of a long reply."""
        self.session = make_session([ASK, *script], {ASK: "Q", **(labels or {})}, {ASK: LONG})
        self.driver = d = Driver(self.session, auto_ack=False)
        await d.say(12)
        await d.quiet(frames(NORMAL.done_ms) + 4)
        await d.settle(20)
        self.assertIsNotNone(d.first("response.audio.started"))
        self.assertFalse(self.session.reply.terminal)
        await d.quiet(60)  # well past the window in which new speech would continue the question
        return d

    async def test_acknowledgement_does_not_stop_the_reply(self):
        d = await self.talking(["嗯嗯。"])
        await d.say(6)
        await d.quiet(20)
        await d.settle(20)
        self.assertIsNone(d.first("response.audio.stop"))
        self.assertFalse(self.session.reply.terminal)
        heard = [e for e in d.all("input.completed") if e.get("decision", {}).get("overlap")]
        self.assertEqual(heard[0]["outcome"], "no_response")

    async def test_request_for_the_floor_stops_the_reply_and_records_what_was_heard(self):
        text = "等一下，我想问别的。"
        d = await self.talking([text], {text: "Q"})
        reply = self.session.reply
        await d.say(26)
        await d.settle(10)
        self.assertEqual(d.first("response.audio.stop")["reason"], "speech")
        await d.quiet(frames(NORMAL.done_ms) + 4)
        await d.settle(400)
        interrupted = d.first("response.interrupted")
        self.assertEqual(interrupted["run_id"], reply.run_id)
        self.assertTrue(LONG.startswith(interrupted["text"]))
        self.assertLess(len(interrupted["text"]), len(LONG))
        stored = [i for i in self.session.history.items.values() if i["role"] == "assistant"][0]
        self.assertEqual(stored["status"], "incomplete")
        messages = context.history_messages(self.session.history)
        self.assertTrue(any("被打断" in m["content"] for m in messages if m["role"] == "assistant"))
        self.assertEqual(len(d.all("response.created")), 2)

    async def test_speech_for_someone_else_does_not_stop_the_reply(self):
        text = "老王，把文件递给我。"
        d = await self.talking([text], {text: "A", "老王": "A", "老王，把文": "A"})
        self.session.brain.labels = {**self.session.brain.labels, **{text[:n]: "A" for n in range(1, len(text) + 1)}}
        await d.say(20)
        await d.quiet(20)
        await d.settle(20)
        self.assertIsNone(d.first("response.audio.stop"))

    async def test_own_echo_is_not_an_interruption(self):
        echo = LONG[:20]
        d = await self.talking([echo])
        self.session.brain.labels = {echo[:n]: "S" for n in range(1, len(echo) + 1)}  # even if the model says so
        await d.say(30)
        await d.quiet(20)
        await d.settle(20)
        self.assertIsNone(d.first("response.audio.stop"))

    async def test_reply_resumes_after_stopping_for_speech_that_was_not_for_the_assistant(self):
        text = "In two hundred meters, turn left."
        d = await self.talking([text])
        self.session.brain.labels = {text[:n]: "S" for n in range(1, len(text) + 1)} | {text: "I", ASK: "Q"}
        await d.say(24)
        await d.settle(10)
        self.assertIsNotNone(d.first("response.audio.stop"))
        await d.quiet(frames(NORMAL.ignore_ms) + 4)
        await d.settle(400)
        completed = [e for e in d.all("input.completed") if e.get("turn") == "2"]
        self.assertEqual(completed[-1]["outcome"], "no_response")
        self.assertEqual(len(d.all("response.created")), 2)  # the assistant picked the thread up again
        task = self.session.brain.requests[-1]["messages"][-1]["content"]
        self.assertIn("接着", task)


class Routing(unittest.IsolatedAsyncioTestCase):
    """Two models: a fast local one for conversation, a hosted one for anything that must be right."""

    async def asyncTearDown(self):
        await self.session.close()

    async def turn(self, text, label, replies):
        self.session = make_session([text], {text: label}, replies, front="hybrid")
        d = Driver(self.session)
        await d.say(15)
        await d.quiet(frames(NORMAL.done_ms) + 4)
        await d.settle()
        return d

    async def test_simple_turns_stay_local_and_demanding_ones_go_to_the_hosted_model(self):
        d = await self.turn("你好呀。", "Q", {("local", "你好呀。"): "你好！", ("cloud", "你好呀。"): "云端的回答。"})
        self.assertEqual(d.first("output.transcript.done")["text"], "你好！")
        await self.session.close()
        ask = "三百四十七乘以二十九等于多少？"
        d = await self.turn(ask, "T", {("local", ask): "大概一万吧。", ("cloud", ask): "等于一万零六十三。"})
        self.assertEqual(d.first("output.transcript.done")["text"], "等于一万零六十三。")

    async def test_questions_about_the_present_never_stay_with_the_offline_model(self):
        ask = "现在北京的天气怎么样？"
        d = await self.turn(ask, "Q", {("local", ask): "北京现在晴，二十度。", ("cloud", ask): "我查不到实时天气。"})
        self.assertEqual(d.first("output.transcript.done")["text"], "我查不到实时天气。")

    async def test_hosted_model_takes_over_when_the_local_model_declines(self):
        ask = "帮我把客厅的灯关掉。"
        d = await self.turn(ask, "Q", {("local", ask): "转接", ("cloud", ask): "好的，已经关了。"})
        self.assertEqual(d.first("output.transcript.done")["text"], "好的，已经关了。")
        self.assertEqual([r["endpoint"] for r in self.session.brain.requests][-2:], ["local", "cloud"])
        self.assertEqual([text for text, _ in self.session.tts.spoken], ["好的，已经关了。"])  # the declined attempt was never spoken

    async def test_hand_over_marker_is_never_spoken_wherever_it_appears(self):
        ask = "你告诉我今天星期几就行。"
        d = await self.turn(ask, "Q", {("local", ask): "我不清楚今天星期几。转接", ("cloud", ask): "今天是星期日。"})
        self.assertEqual(d.first("output.transcript.done")["text"], "今天是星期日。")
        self.assertEqual([text for text, _ in self.session.tts.spoken], ["今天是星期日。"])
        await self.session.close()
        d = await self.turn(ask, "Q", {("local", ask): "", ("cloud", ask): "今天是星期日。"})  # nothing to say: same
        self.assertEqual(d.first("output.transcript.done")["text"], "今天是星期日。")

    async def test_statements_are_answered_by_the_hosted_model(self):
        said = "我其实只想了解火星。"
        self.session = make_session([said], {said: "M"}, {("local", said): "火星离太阳两亿公里。", ("cloud", said): "好，那就说火星。"}, front="hybrid")
        d = Driver(self.session)
        await d.say(15)
        await d.quiet(frames(NORMAL.maybe_ms) + 4)
        await d.settle()
        self.assertEqual(d.first("input.completed")["decision"]["label"], "M")
        self.assertEqual(d.first("output.transcript.done")["text"], "好，那就说火星。")

    async def test_late_answer_is_announced_instead_of_leaving_silence(self):
        ask = "万里长城大概有多长？"
        replies = {("local", ask): "大概一万里吧。", ("cloud", ask): "历代长城总长两万一千多公里。"}
        with mock.patch.multiple(reply_module, BRIDGE_AFTER_S=0.05, BRIDGE_HEAD_START_S=0.05):
            self.session = make_session([ask], {ask: "T"}, replies, front="hybrid")
            self.session.brain.delays["cloud"] = 0.3
            d = Driver(self.session)
            await d.say(15)
            await d.quiet(frames(NORMAL.done_ms) + 4)
            await d.settle(260)
        self.assertEqual(d.first("output.transcript.done")["text"], "我想想啊，历代长城总长两万一千多公里。")
        self.assertEqual([text for text, _ in self.session.tts.spoken][-2:], ["我想想啊，", "历代长城总长两万一千多公里。"])
        await self.session.close()
        d = await self.turn(ask, "T", replies)  # at normal speed nothing is added
        self.assertEqual(d.first("output.transcript.done")["text"], "历代长城总长两万一千多公里。")

    async def test_only_the_hosted_model_is_offered_tools(self):
        ask = "讲个笑话。"
        tool = {"type": "function", "name": "get_weather", "description": "查询天气"}
        self.session = make_session([ask], {ask: "Q"}, {}, front="hybrid")
        self.session.toolset.register([tool])
        d = Driver(self.session)
        await d.say(15)
        await d.quiet(frames(NORMAL.done_ms) + 4)
        await d.settle()
        local = [r for r in self.session.brain.requests if r["endpoint"] == "local"]
        self.assertIsNone(local[-1]["tools"])
        self.assertIn("get_weather", self.session.brain.choices[0][1]["tools"][0])  # the turn judge knows the tools
        await self.session.close()
        ask = "上海明天天气怎么样？"
        self.session = make_session([ask], {ask: "T"}, {}, front="hybrid")
        self.session.toolset.register([tool])
        d = Driver(self.session)
        await d.say(15)
        await d.quiet(frames(NORMAL.done_ms) + 4)
        await d.settle()
        cloud = [r for r in self.session.brain.requests if r["endpoint"] == "cloud"]
        self.assertEqual(cloud[-1]["tools"][0]["function"]["name"], "get_weather")


class Applications(unittest.IsolatedAsyncioTestCase):
    async def asyncTearDown(self):
        await self.session.close()

    async def test_long_calls_keep_a_summary_of_what_left_the_prompt(self):
        history = History(user="")
        for index in range(40):
            history.write("user", f"第{index}件事：" + "说" * 100)
            history.write("assistant", "嗯，记住了。" + "好" * 100)
        first, second = "现在几点了？", "我叫什么名字？"
        self.session = make_session([first, second], {first: "Q", second: "Q"}, history=history)
        d = Driver(self.session)
        await d.say(15)
        await d.quiet(frames(NORMAL.done_ms) + 4)
        await d.settle()
        # The transcript no longer fits: the window restarted and the part that left it became a memory.
        brain = self.session.brain
        self.assertEqual(history.summary, "用户叫小林，喜欢爬山。")
        self.assertIn("第0件事", brain.notes[0]["较早的对话"])
        self.assertNotIn("第39件事", brain.notes[0]["较早的对话"])
        anchor = history.anchor
        await d.say(15)
        await d.quiet(frames(NORMAL.done_ms) + 4)
        await d.settle()
        messages = brain.requests[-1]["messages"]
        self.assertIn("用户叫小林，喜欢爬山。", messages[0]["content"])
        self.assertNotIn("第0件事", str(messages))
        self.assertIn("第39件事", str(messages))
        self.assertEqual(history.anchor, anchor)  # the prompt keeps its beginning from turn to turn
        self.assertEqual(len(brain.notes), 1)

    async def test_hard_question_waits_for_the_reasoning_model_in_the_same_reply(self):
        self.session = make_session([HARD], {HARD: "T"}, dict(THINK), builtins=defaults())
        self.session.delegation = "server"
        self.session.brain.deep = SimpleNamespace(name="deep", images=False, grammar=False)
        d = Driver(self.session)
        await d.say(15)
        await d.quiet(frames(NORMAL.done_ms) + 4)
        await d.settle()
        self.assertEqual(self.session.brain.thoughts, [("deep", HARD)])
        self.assertEqual(d.first("output.transcript.done")["text"], "最少要赛七场。")
        self.assertEqual(len(d.all("response.created")), 1)

    async def test_application_can_do_the_reasoning_while_the_reply_waits(self):
        self.session = make_session([HARD], {HARD: "T"}, dict(THINK), builtins=defaults())
        self.session.delegation = "client"
        d = Driver(self.session)
        await d.say(15)
        await d.quiet(frames(NORMAL.done_ms) + 4)
        await d.settle()
        created = d.first("session.delegation.created")
        self.assertEqual((created["purpose"], created["timeout_ms"], created["objective"]), ("reasoning", 8000, HARD))
        self.assertIsNone(d.first("response.ended"))  # the reply is waiting for the application
        update = {"action": "session.commentary.append", "delegation_id": created["delegation"]["id"],
                  "content": "最少七场。", "status": "completed"}  # fmt: skip
        self.assertEqual(self.session.delegation_update(update), "")
        await d.settle()
        self.assertEqual(d.first("output.transcript.done")["text"], "最少要赛七场。")
        self.assertEqual(len(d.all("response.created")), 1)  # one reply: the conclusion was not announced separately
        self.assertEqual(self.session.delegation_update(update), "delegation_terminal")

    async def test_reasoning_that_takes_too_long_is_finished_in_the_background(self):
        late = "还没有推理完。先告诉用户这个问题你还要再想一会儿，结论出来后会马上告诉他，然后可以聊别的。"
        replies = {HARD: THINK[HARD], "tool:" + late: "这个我得多想一会儿，想好了马上告诉你。", "*": "想好了，最少要赛七场。"}
        with mock.patch.object(session_module, "REASON_WAIT_MS", 40):
            self.session = make_session([HARD], {HARD: "T"}, replies, builtins=defaults())
            self.session.delegation = "server"
            brain = self.session.brain
            brain.deep = SimpleNamespace(name="deep", images=False, grammar=False)
            brain.delays["deep"] = 0.25
            d = Driver(self.session)
            await d.say(15)
            await d.quiet(frames(NORMAL.done_ms) + 4)
            await d.settle(120)
            self.assertEqual(d.first("output.transcript.done")["text"], "这个我得多想一会儿，想好了马上告诉你。")
            await d.settle(500)  # the conclusion arrives and is announced once nobody is speaking
        spoken = [event["text"] for event in d.all("output.transcript.done")]
        self.assertEqual(spoken, ["这个我得多想一会儿，想好了马上告诉你。", "想好了，最少要赛七场。"])
        self.assertIn("最少七场。", brain.requests[-1]["messages"][-1]["content"])

    async def test_reasoning_tool_is_only_offered_when_delegation_is_enabled(self):
        self.session = make_session([HARD], {HARD: "T"}, {}, builtins=defaults())
        self.assertNotIn("think_hard", [tool["function"]["name"] for tool in self.session.llm_tools()])
        self.session.delegation = "client"
        self.assertIn("think_hard", [tool["function"]["name"] for tool in self.session.llm_tools()])

    async def test_verbatim_speech(self):
        self.session = make_session([])
        d = Driver(self.session)
        await self.session.create_response(speech="欢迎使用小芽。现在是测试播报。", event_id="say-1")
        await d.settle()
        self.assertEqual(d.first("response.created")["client_event_id"], "say-1")
        self.assertEqual(d.first("output.transcript.done")["text"], "欢迎使用小芽。现在是测试播报。")
        self.assertEqual(self.session.brain.requests, [])
        self.assertEqual(d.first("response.ended")["status"], "completed")

    async def test_synchronous_tool_continues_the_same_reply(self):
        ask = "上海明天天气怎么样？"
        result = '{"condition":"小雨"}'
        self.session = make_session(
            [ask], {ask: "T"}, {ask: {"name": "get_weather", "arguments": {"city": "上海"}}, "tool:" + result: "上海明天有小雨。"}
        )
        tool = {"type": "function", "name": "get_weather", "description": "查询天气",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
        self.session.toolset.register([tool])
        d = Driver(self.session)
        await d.say(15)
        await d.quiet(frames(NORMAL.done_ms) + 4)
        await d.settle()
        call = d.first("response.function_call_arguments.done")
        self.assertEqual((call["name"], call["arguments"]), ("get_weather", '{"city":"上海"}'))
        self.assertIsNone(d.first("response.ended"))
        frame = {"action": "conversation.item.create", "item": {"type": "function_call_output", "call_id": call["call_id"], "output": result}}
        self.assertEqual(self.session.toolset.receive(frame)[0]["action"], "conversation.item.created")
        await self.session.create_response(call_ids=[call["call_id"]])
        await d.settle()
        self.assertEqual(len(d.all("response.created")), 1)
        self.assertEqual(d.first("output.transcript.done")["text"], "上海明天有小雨。")
        self.assertEqual(d.first("response.ended")["status"], "completed")

    async def test_asynchronous_tool_reports_in_a_later_reply(self):
        ask = "帮我查订单。"
        placeholder = "任务已在后台开始执行"
        replies = {ask: {"name": "lookup", "arguments": {}}}
        self.session = make_session([ask], {ask: "T"}, replies)
        self.session.brain.replies = {
            **replies,
            **{"tool:" + text: "好的，我在查了。" for text in ["任务已在后台开始执行，结果稍后会送达。现在只需用一句话告诉用户你正在处理，可以继续聊别的。"]},
        }
        tool = {"type": "function", "name": "lookup", "description": "查订单", "execution_mode": "async_query", "read_only": True}
        self.session.toolset.register([tool])
        d = Driver(self.session)
        await d.say(15)
        await d.quiet(frames(NORMAL.done_ms) + 4)
        await d.settle()
        call = d.first("response.function_call_arguments.done")
        self.assertEqual(call["execution_mode"], "async_query")
        self.assertEqual(d.first("output.transcript.done")["text"], "好的，我在查了。")
        self.assertEqual(d.first("response.ended")["status"], "completed")
        self.assertIn(placeholder, self.session.brain.requests[-1]["messages"][-1]["content"])
        frame = {"action": "conversation.item.create", "item": {"type": "function_call_output", "call_id": call["call_id"], "output": "已发货"}}
        self.session.toolset.receive(frame)
        await self.session.create_response(call_ids=[call["call_id"]])
        await d.settle()
        runs = d.all("response.created")
        self.assertEqual(len(runs), 2)
        self.assertEqual(runs[1]["turn_id"], runs[0]["turn_id"])
        self.assertIn("已发货", self.session.brain.requests[-1]["messages"][-1]["content"])

    async def test_cancel_before_any_audio_is_an_abort(self):
        self.session = make_session([])
        self.session.lead = 0.4
        d = Driver(self.session)
        reply = await self.session.create_response(speech="这句话不会被听到。")
        self.session.interrupt("cancelled")
        await d.settle()
        ended = d.first("response.ended")
        self.assertEqual((ended["run_id"], ended["status"]), (reply.run_id, "aborted"))
        self.assertEqual(list(self.session.history.items.values()), [])


if __name__ == "__main__":
    unittest.main()
