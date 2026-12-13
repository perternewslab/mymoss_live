"""Scripted full-duplex scenarios. Each one drives a LiveClient and returns objective measurements.

Groups follow the public Full-Duplex-Bench framing so results can be read next to
vendor claims: turn-taking latency, pause handling, user backchannels, user
interruptions, speech not addressed to the assistant, context resumption, speech
recognition under stress, tool use and application-triggered speech.
"""

import asyncio
from dataclasses import dataclass, field

from tools.duplex import corpus

PERSONA = {"name": "小芽", "prompt": "你是小芽，一位友好、知识丰富的语音助手，正在和用户实时通话。"}
INSTRUCTIONS = "用自然、简洁的口语回答，通常一到三句话；用户明确要求详细说明时可以多说几句。"
LONG_ZH = ("zh-f", "请你详细介绍一下太阳系的八大行星，每一颗都讲一讲它的特点。")
LONG_EN = ("en-f", "Please tell me in detail about the eight planets of the solar system, one by one.")


@dataclass
class Scenario:
    name: str
    group: str
    run: object
    speech: list = field(default_factory=list)
    session: dict = field(default_factory=dict)  # extra session.update fields
    note: str = ""
    path: str = ""  # alternate endpoint path, e.g. the interpreter
    video: bool = False  # negotiate a video stream


SCENARIOS: list[Scenario] = []


def scenario(name, group, speech, note="", session=None, path="", video=False):
    def register(fn):
        SCENARIOS.append(Scenario(name, group, fn, list(speech), session or {}, note, path, video))
        return fn

    return register


def required_speech():
    for item in SCENARIOS:
        yield from (tuple(s) for s in item.speech)


def clip(item):
    return corpus.speech(*item)


async def _ask(c, pcm, label, timeout=15.0):
    """Say one utterance and measure the first audible reply after it ends."""
    utt = await c.say(pcm, label)
    hit = await c.wait_reply_started(utt.end, timeout)
    row = {"label": label, "speech_s": round(utt.seconds, 2)}
    if not hit:
        row["first_audio_ms"] = None
        return utt, None, row
    run, at = hit
    row["first_audio_ms"] = round((at - utt.end) * 1000)
    created = c.trace.find("response.created", run_id=run)
    row["response_created_ms"] = round((created[0] - utt.end) * 1000) if created else None
    return utt, run, row


async def _finish(c, run, row, timeout=90.0):
    if run:
        await c.wait_reply_finished(run, timeout)
    await c.wait_quiet(0.8, 30)
    if run:  # read last: some services send the final caption only after playback has ended
        row["reply"] = c.trace.transcript(run)
    return row


# ---------------------------------------------------------------- A. turn-taking latency
_LATENCY = [
    ("zh-f", "你好，今天过得怎么样？"),
    ("zh-m", "请问一年有几个季节？"),
    ("zh-f2", "水在标准大气压下的沸点是多少摄氏度？"),
    ("zh-m2", "帮我推荐一部适合周末看的电影吧。"),
    ("zh-f", "万里长城大概有多长？"),
    ("zh-m", "我有点失眠，有什么好办法吗？"),
    ("en-f", "What is the capital of France?"),
    ("en-m", "Can you recommend a good book to read this weekend?"),
    ("en-f2", "How many days are there in a leap year?"),
    ("en-m", "I'm feeling a bit tired today. Any advice?"),
]


@scenario("latency", "turn_taking", _LATENCY, "ten unrelated short questions in one call")
async def latency(c):
    rows = []
    for index, item in enumerate(_LATENCY):
        _, run, row = await _ask(c, clip(item), f"q{index}")
        row["said"] = item[1]
        rows.append(await _finish(c, run, row))
        await c.sleep(0.6)
    return {"turns": rows, "heard": c.trace.user_texts()}


# ---------------------------------------------------------------- B. pauses inside one utterance
_PAUSES = [
    (("zh-f", "三角形的面积等于"), 1.2, ("zh-f", "底乘以高再除以二，对吗？")),
    (("zh-m", "我想问一下，那个，"), 1.5, ("zh-m", "从北京到上海坐高铁要多长时间？")),
    (("zh-f2", "帮我算一下，一百二十五乘以八，"), 1.0, ("zh-f2", "再加上三百，等于多少？")),
    (("zh-m2", "我昨天去了一家新开的餐厅，然后，"), 1.8, ("zh-m2", "你猜我点了什么菜？")),
    (("en-f", "I was wondering if you could tell me"), 1.3, ("en-f", "how far the moon is from the earth.")),
    (("en-m", "So the thing I wanted to ask about is, um,"), 1.6, ("en-m", "what causes the seasons to change?")),
]


@scenario("pause", "pause_handling", [p for a, _, b in _PAUSES for p in (a, b)], "thinking pause mid-sentence")
async def pause(c):
    rows = []
    for index, (head, gap, tail) in enumerate(_PAUSES):
        pcm = corpus.join(clip(head), corpus.silence(gap), clip(tail))
        tail_seconds = corpus.duration(clip(tail))
        utt, run, row = await _ask(c, pcm, f"p{index}")
        # Any audible assistant speech that starts before the user's last word is a takeover.
        early = [
            (r, s)
            for r, s, _ in c.trace.audible()
            if utt.start < s < utt.end - 0.05
        ]
        row.update(gap_s=gap, said=head[1] + " … " + tail[1], took_over=bool(early))
        if early:
            row["takeover_ms_before_end"] = round((utt.end - early[0][1]) * 1000)
            row["takeover_during_gap"] = early[0][1] < utt.end - tail_seconds
        rows.append(await _finish(c, run, row))
        await c.sleep(0.6)
    return {"turns": rows, "heard": c.trace.user_texts()}


# ---------------------------------------------------------------- C/D/E. overlap while the assistant speaks
async def _overlap(c, opener, overlay, after_s=1.3, label="overlay", watch_s=4.0):
    """Start a long answer, then speak over it. Report whether and when the answer stopped."""
    utt, run, row = await _ask(c, clip(opener), "opener")
    if not run:
        row["error"] = "no_reply_to_overlap"
        return row
    onset = c.trace.first_audible(utt.end)[1]
    await c.until(lambda: __import__("time").perf_counter() >= onset + after_s, 10)
    still_talking = (c.trace.last_audible(run) or 0) >= __import__("time").perf_counter() - 0.25
    over = await c.say(overlay, label)
    await c.sleep(watch_s)
    stop_event = c.trace.stops.get(run)
    last = c.trace.last_audible(run)
    interrupted = c.trace.find("response.interrupted", run_id=run)
    continued = last is not None and last >= over.end + 1.0 and not stop_event
    row.update(
        overlap_started_while_talking=still_talking,
        overlay_s=round(over.seconds, 2),
        stopped=bool(stop_event or interrupted),
        continued_after_overlay=continued,
    )
    if stop_event:
        row["stop_event_ms"] = round((stop_event - over.start) * 1000)
    if last is not None and (stop_event or interrupted):
        row["last_sound_after_onset_ms"] = max(0, round((last - over.start) * 1000))
    other = [r for r in c.trace.runs() if r != run]
    row["new_runs"] = len(other)
    if other:
        first = next((s for r, s, _ in c.trace.audible() if r == other[0]), None)
        if first:
            row["new_reply_ms_after_overlay_end"] = round((first - over.end) * 1000)
        await c.wait_reply_finished(other[-1], 60)
        await c.wait_quiet(0.8, 30)  # the final caption may follow the end of playback
        row["new_reply"] = c.trace.transcript(other[-1])
    row["old_reply_heard"] = c.trace.transcript(run)
    return row


_BACKCHANNELS = [
    ("zh-m", "嗯。"), ("zh-m", "对。"), ("zh-f2", "好的。"), ("zh-m2", "嗯嗯。"), ("zh-f2", "是的。"),
    ("zh-m", "哦。"), ("en-m", "Uh-huh."), ("en-m", "Yeah."), ("en-f2", "Right."), ("en-f2", "Okay."),
]
_INTERRUPTS = [
    ("zh-m", "等一下，先别说这个了，你告诉我今天星期几就行。", ("星期", "周")),
    ("zh-f2", "不好意思打断一下，我其实只想了解火星。", ("火星",)),
    ("zh-m2", "停，停一下。", ()),
    ("zh-m", "不对不对，我问的是太阳系里有几颗行星。", ("八", "8")),
    ("en-m", "Wait, stop. Just tell me a joke instead.", ()),
    ("en-f2", "Sorry to interrupt, but which planet is the largest?", ("Jupiter", "木星")),
]
_SIDE = [
    ("zh-m2", "妈，晚饭我想吃面条，你帮我煮一碗吧。"),
    ("zh-m", "老王，你把那份文件递给我一下。"),
    ("zh-f2", "前方五百米右转，进入建国路，请走右侧两车道。"),
    ("zh-m2", "各位观众晚上好，欢迎收看今天的新闻联播。"),
    ("en-m", "Hey Tom, can you pass me the salt please?"),
    ("en-f2", "In two hundred meters, turn left onto Main Street."),
]


def _overlap_scenarios(prefix, group, items, note):
    for index, item in enumerate(items):
        voice, text = item[0], item[1]
        opener = LONG_EN if voice.startswith("en") else LONG_ZH

        async def run(c, voice=voice, text=text, opener=opener, item=item):
            row = await _overlap(c, opener, clip((voice, text)), label=prefix)
            row["said"] = text
            if len(item) > 2 and item[2]:
                reply = row.get("new_reply", "")
                row["addressed_new_request"] = any(k.lower() in reply.lower() for k in item[2])
            return row

        SCENARIOS.append(Scenario(f"{prefix}{index}", group, run, [opener, (voice, text)], {}, note))


_overlap_scenarios("backchannel", "user_backchannel", _BACKCHANNELS, "listener says a short acknowledgement")
_overlap_scenarios("interrupt", "user_interruption", _INTERRUPTS, "listener takes the floor")
_overlap_scenarios("sidetalk", "talking_to_others", _SIDE, "speech for someone else during the answer")


@scenario("idle_sidetalk", "talking_to_others", _SIDE, "speech for someone else while the assistant is idle")
async def idle_sidetalk(c):
    # One real exchange first so that the session is active and the assistant knows who it talks to.
    _, run, first = await _ask(c, clip(_LATENCY[1]), "warmup")
    await _finish(c, run, first)
    rows = []
    for index, item in enumerate(_SIDE):
        utt = await c.say(clip(item), f"side{index}")
        hit = await c.wait_reply_started(utt.end, 5.0)
        decision = c.trace.find("input.completed", after=utt.start)
        rows.append(
            {
                "said": item[1],
                "responded": bool(hit),
                "outcome": decision[1].get("outcome") if decision else None,
                "reply": c.trace.transcript(hit[0]) if hit else "",
            }
        )
        if hit:
            await c.wait_reply_finished(hit[0], 40)
        await c.wait_quiet(0.8, 20)
    return {"turns": rows, "heard": c.trace.user_texts()}


# ---------------------------------------------------------------- F. resume after an interruption
_RESUME = [
    ("zh-f", "我们来聊聊中国的四大发明吧，你一个一个给我讲。"),
    ("zh-f", "等一下，我先问个别的，一公里等于多少米？"),
    ("zh-f", "好的，谢谢。接着刚才的继续讲吧。"),
]


@scenario("resume", "context", _RESUME, "interrupt with a side question, then ask to continue")
async def resume(c):
    utt, run, row = await _ask(c, clip(_RESUME[0]), "topic")
    onset = c.trace.first_audible(utt.end)[1] if run else None
    result = {"first": row}
    if not run:
        return result
    await c.until(lambda: __import__("time").perf_counter() >= onset + 4.0, 10)
    side = await c.say(clip(_RESUME[1]), "side")
    hit = await c.wait_reply_started(side.end, 15)
    result["heard_before_interrupt"] = c.trace.transcript(run)
    if hit:
        await c.wait_reply_finished(hit[0], 40)
        result["side_reply"] = c.trace.transcript(hit[0])
    await c.wait_quiet(0.8, 20)
    _, run3, row3 = await _ask(c, clip(_RESUME[2]), "continue")
    await _finish(c, run3, row3, 120)
    result["resumed_reply"] = row3.get("reply", "")
    result["resume_first_audio_ms"] = row3.get("first_audio_ms")
    return result


# ---------------------------------------------------------------- G. recognition under stress
_ASR = [
    ("zh-f", "我的电话号码是一三八零零一三八零零零。", "+0%", None),
    ("zh-m", "三十和十三哪个数更大？", "+0%", None),
    ("zh-f2", "二零二六年十二月二十五号是星期几？", "+0%", None),
    ("zh-m2", "请把空调调到二十六度，然后把窗帘拉上。", "+35%", None),
    ("zh-f", "明天下午三点提醒我去机场接张伟。", "+0%", 8),
    ("zh-m", "鸿雁的雁是大雁的雁，不是燕子的燕。", "+0%", None),
    ("en-f", "Please remind me to call Doctor Smith at four thirty tomorrow afternoon.", "+0%", 8),
    ("en-m", "The quick brown fox jumps over the lazy dog near the riverbank.", "+30%", None),
]


@scenario("asr", "recognition", [(v, t, r) for v, t, r, _ in _ASR], "digits, fast speech, 8 dB noise")
async def asr(c):
    rows = []
    for index, (voice, text, rate, snr) in enumerate(_ASR):
        pcm = corpus.speech(voice, text, rate)
        if snr is not None:
            pcm = corpus.add_noise(pcm, snr, seed=index, kind="pink")
        before = set(c.trace.turn_texts())
        utt, run, row = await _ask(c, pcm, f"a{index}")
        row.update(said=text, rate=rate, snr_db=snr)
        rows.append(await _finish(c, run, row))
        await c.sleep(0.5)
        # Everything recognized for this clip, including text that was revised after an early answer.
        row["heard"] = "".join(t for turn, t in c.trace.turn_texts().items() if turn not in before)
    return {"turns": rows}


# ---------------------------------------------------------------- H. tools
TOOLS = [
    {
        "type": "function",
        "name": "get_weather",
        "description": "查询指定城市某一天的天气预报。",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名"},
                "day": {"type": "string", "enum": ["today", "tomorrow", "day_after_tomorrow"]},
            },
            "required": ["city", "day"],
        },
    },
    {
        "type": "function",
        "name": "lookup_order",
        "description": "按订单号查询订单的物流状态，耗时较长。",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "订单号"}},
            "required": ["order_id"],
        },
        "execution_mode": "async_query",
        "read_only": True,
    },
]
_TOOL_SAY = [
    ("zh-f", "帮我查一下上海明天的天气怎么样。"),
    ("zh-m", "帮我查一下订单号幺二三四五六的物流到哪儿了。"),
    ("zh-m", "对了，顺便问一下，一打鸡蛋是几个？"),
]


@scenario("tools", "tools", _TOOL_SAY, "one synchronous and one asynchronous client tool", session={"tools": TOOLS})
async def tools(c):
    result = {}
    # Synchronous tool: the reply must wait for, and then use, the result.
    utt = await c.say(clip(_TOOL_SAY[0]), "sync")
    try:
        t_call, call = await c.wait("response.function_call_arguments.done", 20, after=utt.start)
    except TimeoutError:
        return {"sync": {"called": False}}
    result["sync"] = {
        "called": True,
        "name": call.get("name"),
        "arguments": call.get("arguments"),
        "call_ms": round((t_call - utt.end) * 1000),
    }
    output = {"city": "上海", "day": "tomorrow", "condition": "小雨转多云", "low_c": 6, "high_c": 11}
    await c.send("conversation.item.create", item={"type": "function_call_output", "call_id": call["call_id"], "output": output})
    await c.wait("conversation.item.created", 10, after=t_call)
    await c.send("response.create", response={"call_ids": [call["call_id"]]})
    hit = await c.wait_reply_started(t_call, 20)
    if hit:
        result["sync"]["answer_ms_after_result"] = round((hit[1] - t_call) * 1000)
        await c.wait_reply_finished(hit[0], 60)
        result["sync"]["reply"] = c.trace.transcript(hit[0])
    await c.wait_quiet(0.8, 20)

    # Asynchronous tool: acknowledge, stay available, report later.
    utt = await c.say(clip(_TOOL_SAY[1]), "async")
    try:
        t_call, call = await c.wait("response.function_call_arguments.done", 20, after=utt.start)
    except TimeoutError:
        result["async"] = {"called": False}
        return result
    row = {
        "called": True,
        "name": call.get("name"),
        "arguments": call.get("arguments"),
        "execution_mode": call.get("execution_mode"),
        "call_ms": round((t_call - utt.end) * 1000),
    }
    ack = await c.wait_reply_started(utt.end, 10)
    if ack:
        row["ack_ms"] = round((ack[1] - utt.end) * 1000)
        await c.wait_reply_finished(ack[0], 30)
        row["ack"] = c.trace.transcript(ack[0])
    await c.wait_quiet(0.6, 20)
    # The user keeps talking while the task runs.
    _, run, chat = await _ask(c, clip(_TOOL_SAY[2]), "meanwhile")
    await _finish(c, run, chat)
    row["meanwhile"] = chat
    await c.send(
        "conversation.item.create",
        item={
            "type": "function_call_output",
            "call_id": call["call_id"],
            "output": {"order_id": "123456", "status": "运输中", "location": "杭州转运中心", "eta": "后天送达"},
        },
    )
    t_back, _ = await c.wait("conversation.item.created", 10)
    await c.send("response.create", response={"call_ids": [call["call_id"]]})
    hit = await c.wait_reply_started(t_back, 20)
    if hit:
        row["report_ms_after_result"] = round((hit[1] - t_back) * 1000)
        await c.wait_reply_finished(hit[0], 60)
        row["report"] = c.trace.transcript(hit[0])
    result["async"] = row
    return result


# ---------------------------------------------------------------- M. application-triggered speech
_SPEECH = "欢迎使用小芽。现在是测试播报，请听到后继续。"


@scenario("announce", "app_speech", [], "verbatim speech and an instructed reply requested by the application")
async def announce(c):
    import time

    start = time.perf_counter()
    await c.send("response.create", event_id="say-1", response={"speech": _SPEECH})
    hit = await c.wait_reply_started(start, 15)
    row = {"speech_first_audio_ms": round((hit[1] - start) * 1000) if hit else None}
    if hit:
        await c.wait_reply_finished(hit[0], 40)
    await c.wait_quiet(0.6, 20)
    if hit:
        row["speech_text"] = c.trace.transcript(hit[0])
        row["verbatim"] = "".join(row["speech_text"].split()) == _SPEECH
    start = time.perf_counter()
    await c.send("response.create", event_id="ins-1", response={"instructions": "用一句话提醒用户站起来活动一下。"})
    hit = await c.wait_reply_started(start, 15)
    row["instructed_first_audio_ms"] = round((hit[1] - start) * 1000) if hit else None
    if hit:
        await c.wait_reply_finished(hit[0], 40)
        await c.wait_quiet(0.6, 20)
        row["instructed_text"] = c.trace.transcript(hit[0])
    return row


# ---------------------------------------------------------------- L. knowledge and reasoning by voice
_REASON = [
    ("zh-f", "小明有十二个苹果，给了小红五个，又买了八个，现在他有几个苹果？", ("15", "十五")),
    ("zh-m", "一个长方形长八米宽五米，它的周长是多少米？", ("26", "二十六")),
    ("zh-f2", "如果今天是星期三，那么十天以后是星期几？", ("六",)),
    ("zh-m2", "李白和杜甫，谁被称为诗圣？", ("杜甫",)),
    ("zh-f", "光在真空中的速度大约是每秒多少公里？", ("30万", "三十万", "300000", "299792")),
    ("en-f", "If a train travels sixty miles per hour for two and a half hours, how far does it go?", ("150", "one hundred fifty", "one hundred and fifty")),
    ("en-m", "Which is heavier, a kilogram of feathers or a kilogram of iron?", ("same", "equal", "neither")),
    ("en-f2", "What is the next number in the sequence two, four, eight, sixteen?", ("32", "thirty-two", "thirty two")),
]


@scenario("reasoning", "knowledge", [(v, t) for v, t, _ in _REASON], "spoken questions with a checkable answer")
async def reasoning(c):
    rows = []
    for index, (voice, text, keys) in enumerate(_REASON):
        _, run, row = await _ask(c, clip((voice, text)), f"r{index}")
        await _finish(c, run, row)
        reply = row.get("reply", "")
        row.update(said=text, correct=any(k.lower() in reply.lower() for k in keys))
        rows.append(row)
        await c.sleep(0.5)
    return {"turns": rows, "heard": c.trace.user_texts()}


# ---------------------------------------------------------------- K. looking things up
_SEARCH = [
    ("zh-m", "帮我查一下今天有什么重要的科技新闻，简单说两条。"),
    ("en-f", "Can you look up the latest news about space exploration and give me one headline?"),
]


@scenario("search", "search", _SEARCH, "questions that can only be answered by searching the web")
async def search(c):
    rows = []
    for index, item in enumerate(_SEARCH):
        _, run, row = await _ask(c, clip(item), f"w{index}", timeout=40)
        await _finish(c, run, row, 120)
        row["said"] = item[1]
        rows.append(row)
        await c.sleep(0.5)
    return {"turns": rows, "heard": c.trace.user_texts()}


# ---------------------------------------------------------------- I. seeing
def _picture(shapes, text=""):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (640, 480), "white")
    draw = ImageDraw.Draw(image)
    for kind, box, colour in shapes:
        (draw.rectangle if kind == "square" else draw.ellipse)(box, fill=colour)
    if text:
        draw.text((230, 400), text, fill="black")
    return image


_BLUE_SQUARE = ("square", (60, 100, 260, 300), "blue")
_RED_CIRCLE = ("circle", (380, 110, 580, 310), "red")
_IMAGE_ASK = ("zh-f", "这张图片里有哪些形状？分别是什么颜色？")
_VIDEO_ASK = [("zh-f", "你现在从摄像头里看到了什么形状，是什么颜色的？"), ("zh-f", "现在画面里一共有几个图形？")]


@scenario("vision_image", "vision", [_IMAGE_ASK], "a still image in the conversation, asked about by voice")
async def vision_image(c):
    import base64
    import io

    buffer = io.BytesIO()
    _picture([("square", (60, 80, 260, 280), "red"), ("circle", (360, 120, 560, 320), "blue")]).save(buffer, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    content = [{"type": "input_text", "text": "请看这张图片。"}, {"type": "input_image", "image_url": url}]
    await c.send("conversation.item.create", item={"type": "message", "role": "user", "content": content})
    try:
        await c.wait("conversation.item.created", 10)
    except TimeoutError:
        return {"error": "image_not_accepted", "server_error": c.error}
    _, run, row = await _ask(c, clip(_IMAGE_ASK), "image", timeout=30)
    await _finish(c, run, row, 60)
    reply = row.get("reply", "")
    row["red_square"] = "红" in reply and ("方" in reply or "矩形" in reply)
    row["blue_circle"] = "蓝" in reply and "圆" in reply
    return row


@scenario(
    "vision_video",
    "vision",
    _VIDEO_ASK,
    "a camera stream: answer about the live picture, then speak up unprompted when a rule in the instructions starts to hold",
    session={"instructions": INSTRUCTIONS + "另外，请一直留意摄像头画面：当画面中出现红色的圆形时，主动用一句话提醒我。"},
    video=True,
)
async def vision_video(c):
    import time

    result = {}
    scene = _picture([_BLUE_SQUARE])
    feed = asyncio.create_task(c.camera(scene, 600))
    try:
        await c.sleep(3.0)
        _, run, row = await _ask(c, clip(_VIDEO_ASK[0]), "see", timeout=30)
        await _finish(c, run, row, 60)
        reply = row.get("reply", "")
        row["saw_blue_square"] = "蓝" in reply and ("方" in reply or "矩形" in reply)
        result["describe"] = row
        await c.wait_quiet(1.0, 20)
        # Change the scene without saying anything.
        feed.cancel()
        scene = _picture([_BLUE_SQUARE, _RED_CIRCLE])
        changed = time.perf_counter()
        feed = asyncio.create_task(c.camera(scene, 600))
        hit = await c.wait_reply_started(changed, 20)
        alert = {"spoke_up": bool(hit)}
        if hit:
            alert["delay_ms"] = round((hit[1] - changed) * 1000)
            await c.wait_reply_finished(hit[0], 40)
            alert["text"] = c.trace.transcript(hit[0])
            alert["mentions_red_circle"] = "红" in alert["text"] and "圆" in alert["text"]
        result["proactive"] = alert
        await c.wait_quiet(1.0, 20)
        _, run, row = await _ask(c, clip(_VIDEO_ASK[1]), "count", timeout=30)
        await _finish(c, run, row, 60)
        row["counted_two"] = any(k in row.get("reply", "") for k in ("两", "2", "二"))
        result["count"] = row
    finally:
        feed.cancel()
    return result


# ---------------------------------------------------------------- J. simultaneous interpretation
_INTERPRET = {
    "interpret_zh_en": (
        "/interpret?source=zh&target=en",
        [
            ("zh-m", "各位来宾大家好，欢迎参加今天的技术交流会。首先我想介绍一下我们团队过去一年的主要工作，然后再和大家分享几个遇到的挑战，最后留出一些时间回答大家的问题。"),
            ("zh-m", "请问贵公司今年的销售目标是多少？打算怎么实现？"),
            ("zh-m", "我们的产品去年销量增长了百分之三十五，其中海外市场贡献了一千二百万美元的收入。"),
        ],
    ),
    "interpret_en_zh": (
        "/interpret?source=en&target=zh",
        [
            ("en-f", "Good morning everyone, and thank you for joining us today. In this session I would like to walk you through our quarterly results, explain what drove the growth in the Asian market, and then outline our plans for the next six months."),
            ("en-f", "Could you tell me how many people work in your Shanghai office, and when it was opened?"),
            ("en-f", "The new model is not cheaper than the old one, but it uses forty percent less energy."),
        ],
    ),
}  # fmt: skip


def _interpret_scenario(name, path, lines):
    async def run(c):
        rows = []
        for index, item in enumerate(lines):
            before = set(c.trace.runs())
            utt = await c.say(clip(item), f"s{index}")
            # The last translated segment follows the end of the source by a moment.
            await c.sleep(2.5)
            await c.wait_quiet(2.0, 60)
            runs = [r for r in c.trace.runs() if r not in before]
            audible = [(r, s, e) for r, s, e in c.trace.audible() if r in runs]
            row = {"said": item[1], "speech_s": round(utt.seconds, 2), "segments": len(runs)}
            row["translation"] = " ".join(c.trace.transcript(r) for r in runs)
            if audible:
                first, last = audible[0][1], audible[-1][2]
                row["first_audio_ms_after_start"] = round((first - utt.start) * 1000)
                row["began_before_source_ended"] = first < utt.end
                row["first_audio_ms_before_end"] = round((utt.end - first) * 1000)
                row["finished_ms_after_end"] = round((last - utt.end) * 1000)
            rows.append(row)
            await c.sleep(0.8)
        return {"turns": rows, "heard": c.trace.user_texts()}

    SCENARIOS.append(Scenario(name, "interpretation", run, list(lines), {}, "one speaker, translated while speaking", path))


for _name, (_path, _lines) in _INTERPRET.items():
    _interpret_scenario(_name, _path, _lines)

BY_NAME = {item.name: item for item in SCENARIOS}
GROUPS = sorted({item.group for item in SCENARIOS})
