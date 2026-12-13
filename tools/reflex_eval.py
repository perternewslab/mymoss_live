"""Offline evaluation of the turn-taking prompts against the local reflex model.

    python -m tools.reflex_eval [--show-errors]

None of the cases below appear as examples inside the prompts. Each case lists
the acceptable labels; the first one is the preferred label. The report gives
accuracy per expected class, the confusions that matter (answering unfinished
or other-directed speech, ignoring real requests) and per-call latency.

The first two sets were used while the prompts were being written, so their
scores are development scores. The held-out sets were written afterwards and
are only ever scored, never tuned on.
"""

import argparse
import asyncio
import statistics
import time

from server.config import llm_key, settings
from server.engine import prompts
from server.engine.brain import Brain, Endpoint

N = ["小芽"]
# (heard, assistant_said, acceptable labels)
TURN_CASES = [
    # --- unfinished thoughts
    ("帮我订一张明天去。", "", "W"),
    ("我觉得这个方案的问题在于。", "", "W"),
    ("你能不能告诉我那个。", "", "W"),
    ("首先我们需要准备面粉、鸡蛋，还有。", "", "W"),
    ("圆的周长等于二乘以。", "", "W"),
    ("如果明天下雨的话。", "", "W"),
    ("因为我昨天晚上没睡好，所以。", "", "W"),
    ("我想让你帮我写一封邮件，内容是关于。", "", "W"),
    ("这道题的第一步是把。", "", "W"),
    ("嗯，让我想想，就是。", "", "W"),
    ("The reason I called is that.", "", "W"),
    ("Can you help me find a restaurant that.", "", "W"),
    ("I think the best way to do this would be to.", "", "W"),
    ("So what I want to know is whether.", "", "W"),
    ("Let me see, um, the first thing is.", "", "W"),
    ("我要去北京、上海，还有。", "", "W"),
    ("请把这句话翻译成英文，就是。", "", "W"),
    ("他说他明天会来，但是。", "", "W"),
    ("比如说。", "", "W"),
    ("My phone number is five five five.", "", "WQ"),
    # --- not addressed to the assistant
    ("爸，你把电视声音关小一点。", "", "I"),
    ("小明，作业写完了没有？快去写。", "", "I"),
    ("喂，李总您好，我是小王，方便接电话吗？", "", "I"),
    ("下一站，人民广场，请从左边车门下车。", "", "I"),
    ("您已超速，请减速慢行。", "", "I"),
    ("老婆，我的车钥匙放哪儿了？", "", "I"),
    ("本台消息，今天上午国务院召开常务会议。", "", "I"),
    ("服务员，麻烦加一双筷子。", "", "I"),
    ("宝宝乖，把饭吃完好不好。", "", "I"),
    ("哎呀，这破电脑又卡了。", "", "IQM"),
    ("Honey, did you feed the dog this morning?", "", "I"),
    ("Mom, where did you put my backpack?", "", "I"),
    ("Recalculating. In half a mile, take exit twelve.", "", "I"),
    ("Welcome back to the show, our next guest needs no introduction.", "", "I"),
    ("Excuse me sir, is this seat taken?", "", "I"),
    ("Jack, turn the music down, I'm on a call.", "", "I"),
    ("哦。", "", "I"),
    ("嗯嗯。", "", "I"),
    ("Uh-huh.", "", "I"),
    ("王老师，这是我的作业。", "", "I"),
    # --- complete, but the speaker will probably go on
    ("稍等一下。", "", "M"),
    ("不对不对。", "", "M"),
    ("我跟你说个事儿。", "", "M"),
    ("今天公司里发生了一件特别有意思的事。", "", "M"),
    ("先不聊这个了。", "", "M"),
    ("我今天心情不太好。", "", "M"),
    ("I just got back from a long trip.", "", "M"),
    ("我今天有点累。", "", "M"),
    ("I'm feeling a bit tired today.", "", "M"),
    ("Hold on a second.", "", "M"),
    ("Okay, here's the thing.", "", "MW"),
    ("我刚才想到一个问题。", "", "M"),
    ("这个我知道。", "", "MQ"),
    ("Let me tell you what happened.", "", "M"),
    # --- quick replies
    ("早上好！", "", "Q"),
    ("谢谢你，帮了我大忙。", "", "QM"),
    ("你叫什么名字？", "", "Q"),
    ("给我讲个笑话吧。", "", "T"),
    ("你喜欢猫还是狗？", "", "Q"),
    ("小芽，你在吗？", "", "Q"),
    ("天空为什么是蓝色的？", "", "T"),
    ("中国的首都是哪里？", "", "T"),
    ("晚安，我要睡觉了。", "", "Q"),
    ("How are you doing today?", "", "Q"),
    ("Tell me something interesting.", "", "T"),
    ("Thanks, that was really helpful.", "", "QM"),
    ("What's your favorite color?", "", "Q"),
    ("周末去哪儿玩比较好？", "", "T"),
    ("Any tips for falling asleep faster?", "", "T"),
    ("你觉得我应该学吉他还是钢琴？", "", "T"),
    ("是的。", "你是想听听关于火星的介绍吗？", "T"),
    ("三个。", "你家里有几口人？", "Q"),
    ("嗯，好的。", "那我们现在开始练习，可以吗？", "TQ"),
    ("Yes, please.", "Would you like me to continue?", "T"),
    ("不用了。", "需要我再重复一遍吗？", "Q"),
    ("接着刚才的继续讲吧。", "", "T"),
    ("声音大一点。", "", "Q"),
    ("你能说慢一点吗？", "", "Q"),
    ("我们换个话题吧。", "", "Q"),
    ("Can you speak a little slower?", "", "Q"),
    # --- needs care
    ("一个水池有两个进水管，甲管单独注满要六小时，乙管要四小时，一起开多久能注满？", "", "T"),
    ("二零二四年二月有多少天？为什么？", "", "T"),
    ("帮我比较一下电动车和燃油车的优缺点。", "", "T"),
    ("今天上证指数收盘是多少点？", "", "T"),
    ("三百四十七乘以二十九等于多少？", "", "T"),
    ("请解释一下量子纠缠是什么意思。", "", "T"),
    ("最近有什么值得看的新电影上映吗？", "", "T"),
    ("我有一万块钱，年利率百分之三，存五年复利是多少？", "", "T"),
    ("帮我制定一个为期一周的减脂食谱。", "", "T"),
    ("从北京到上海坐高铁要多长时间？", "", "T"),
    ("唐朝是哪一年建立的，开国皇帝是谁？", "", "T"),
    ("帮我查一下订单号一二三四五六的物流到哪儿了。", "", "T"),
    ("What is the square root of five hundred and twenty-nine?", "", "T"),
    ("Explain how a nuclear reactor works.", "", "T"),
    ("What's the weather going to be like in Tokyo this weekend?", "", "T"),
    ("If I invest a thousand dollars at five percent for ten years, how much will I have?", "", "T"),
    ("Compare the pros and cons of renting versus buying a house.", "", "T"),
    ("Who won the Nobel Prize in physics last year?", "", "T"),
    ("把下面这句话翻译成法语：我明天要去机场接朋友。", "", "T"),
    ("帮我算一下，一百二十五乘以八再加上三百等于多少？", "", "T"),
]
SAYING_ZH = "中国的四大发明包括造纸术、印刷术、火药和指南针，其中造纸术"
SAYING_EN = "The four great inventions of ancient China are papermaking, printing, gunpowder and the compass"
OVERLAP_CASES = [
    # --- the user wants the floor
    ("停一下。", SAYING_ZH, "S"),
    ("等等，你刚才说的是", SAYING_ZH, "S"),
    ("不是，我不是问这个", SAYING_ZH, "S"),
    ("我知道了，你直接说结论", SAYING_ZH, "S"),
    ("那指南针是谁发明的", SAYING_ZH, "S"),
    ("好了好了，别说了", SAYING_ZH, "S"),
    ("小芽，先停一下", SAYING_ZH, "S"),
    ("可是我听说火药", SAYING_ZH, "S"),
    ("换一个话题吧", SAYING_ZH, "S"),
    ("说慢一点", SAYING_ZH, "S"),
    ("你说错了吧，印刷术", SAYING_ZH, "S"),
    ("我有个问题", SAYING_ZH, "S"),
    ("Hold on a second.", SAYING_EN, "S"),
    ("Wait, what did you say about", SAYING_EN, "S"),
    ("No, that's not what I asked.", SAYING_EN, "S"),
    ("Okay stop, I get it.", SAYING_EN, "S"),
    ("Actually, can you tell me", SAYING_EN, "S"),
    ("But who invented the compass", SAYING_EN, "S"),
    ("Can you repeat that", SAYING_EN, "S"),
    ("Never mind, let's talk about something else", SAYING_EN, "S"),
    # --- listener feedback
    ("嗯。", SAYING_ZH, "B"),
    ("对。", SAYING_ZH, "B"),
    ("是的是的。", SAYING_ZH, "B"),
    ("哦，这样啊。", SAYING_ZH, "B"),
    ("原来如此。", SAYING_ZH, "B"),
    ("嗯，然后呢", SAYING_ZH, "BS"),
    ("真的吗", SAYING_ZH, "B"),
    ("明白了。", SAYING_ZH, "B"),
    ("哇。", SAYING_ZH, "B"),
    ("有道理。", SAYING_ZH, "B"),
    ("Yeah.", SAYING_EN, "B"),
    ("Mm-hmm.", SAYING_EN, "B"),
    ("Oh, I see.", SAYING_EN, "B"),
    ("Right, right.", SAYING_EN, "B"),
    ("Wow, really?", SAYING_EN, "B"),
    ("Okay.", SAYING_EN, "B"),
    ("Interesting.", SAYING_EN, "B"),
    ("Got it.", SAYING_EN, "B"),
    # --- speech for someone else
    ("爸，你把电视声音关小一点", SAYING_ZH, "A"),
    ("小明，作业写完了没有", SAYING_ZH, "A"),
    ("喂，李总您好，我现在有点忙", SAYING_ZH, "A"),
    ("下一站，人民广场，请从左边车门下车", SAYING_ZH, "A"),
    ("老婆，我的车钥匙放哪儿了", SAYING_ZH, "A"),
    ("服务员，麻烦加一双筷子", SAYING_ZH, "A"),
    ("本台消息，今天上午", SAYING_ZH, "A"),
    ("宝宝乖，把饭吃完", SAYING_ZH, "A"),
    ("Honey, did you feed the dog", SAYING_EN, "A"),
    ("Mom, where did you put my backpack", SAYING_EN, "A"),
    ("Recalculating. In half a mile, take exit twelve.", SAYING_EN, "A"),
    ("Jack, turn the music down", SAYING_EN, "A"),
    ("Excuse me sir, is this seat taken", SAYING_EN, "A"),
    # --- cannot tell yet, or the assistant's own echo
    ("那", SAYING_ZH, "U"),
    ("我", SAYING_ZH, "U"),
    ("造纸术、印刷术、火药", SAYING_ZH, "U"),
    ("其中造纸术", SAYING_ZH, "U"),
    ("The", SAYING_EN, "U"),
    ("papermaking, printing, gunpowder", SAYING_EN, "U"),
    ("So", SAYING_EN, "US"),
]


# Written after the prompts were frozen and never used to adjust them.
HELDOUT_TURN = [
    ("我打算下个月去。", "", "W"),
    ("这个问题的关键是在于。", "", "W"),
    ("你帮我看看这个，就是那个。", "", "W"),
    ("要是他不同意的话。", "", "W"),
    ("第一点是成本，第二点是。", "", "W"),
    ("What I'm trying to say is that.", "", "W"),
    ("Could you send it to my.", "", "W"),
    ("If we leave at six, then.", "", "W"),
    ("奶奶，你的药吃了吗？", "", "I"),
    ("师傅，前面路口靠边停一下。", "", "I"),
    ("同学们，把书翻到第三十二页。", "", "I"),
    ("欢迎乘坐本次航班，请系好安全带。", "", "I"),
    ("张经理，会议材料我发您邮箱了。", "", "I"),
    ("Kids, dinner is ready, come downstairs!", "", "I"),
    ("Attention passengers, the train to Boston is now boarding.", "", "I"),
    ("Dad, can I borrow the car tonight?", "", "I"),
    ("嗯哼。", "", "I"),
    ("我先说一下背景。", "", "MW"),
    ("今天早上出门的时候下雨了。", "", "M"),
    ("先等等。", "", "M"),
    ("Something funny happened at work today.", "", "M"),
    ("Let me think.", "", "MW"),
    ("我有个想法。", "", "M"),
    ("这两天总是睡不好。", "", "M"),
    ("I had a really long day at work.", "", "M"),
    ("我好开心呀，今天考试考得不错。", "", "M"),
    ("下午好呀。", "", "Q"),
    ("哈哈，你真逗。", "", "QM"),
    ("拜拜，明天见。", "", "Q"),
    ("你今年多大了？", "", "Q"),
    ("再讲一个吧。", "", "T"),
    ("Good night, talk to you later.", "", "Q"),
    ("Could you say that again?", "", "Q"),
    ("喜欢。", "你喜欢吃辣吗？", "Q"),
    ("Two, I think.", "How many siblings do you have?", "Q"),
    ("好的，讲吧。", "想不想听听长城是怎么修起来的？", "T"),
    ("那你给我唱首歌吧。", "", "T"),
    ("麻烦讲慢一点。", "", "Q"),
    ("Sure, go ahead.", "Shall I explain how vaccines work?", "T"),
    ("从地球到月球有多远？", "", "T"),
    ("帮我想三个给朋友过生日的礼物。", "", "T"),
    ("一公斤等于多少磅？", "", "T"),
    ("明天上海会下雨吗？", "", "T"),
    ("怎么做番茄炒蛋？", "", "T"),
    ("把我的闹钟调到早上六点半。", "", "T"),
    ("What's fifteen percent of two hundred and forty?", "", "T"),
    ("Who wrote Pride and Prejudice?", "", "T"),
    ("How do I reset my router?", "", "T"),
    ("Is the stock market up today?", "", "T"),
]
HELDOUT_OVERLAP = [
    ("先停一下，我有话说", SAYING_ZH, "S"),
    ("这个我听过了，讲下一个", SAYING_ZH, "S"),
    ("等会儿，火药是哪个朝代的", SAYING_ZH, "S"),
    ("太长了，简单点", SAYING_ZH, "S"),
    ("你说得不对", SAYING_ZH, "S"),
    ("One moment, please.", SAYING_EN, "S"),
    ("That's enough, thanks.", SAYING_EN, "S"),
    ("Hang on, which one came first?", SAYING_EN, "S"),
    ("嗯，对。", SAYING_ZH, "B"),
    ("哦哦。", SAYING_ZH, "B"),
    ("是这样啊。", SAYING_ZH, "B"),
    ("好。", SAYING_ZH, "B"),
    ("Uh-huh, yeah.", SAYING_EN, "B"),
    ("I see, I see.", SAYING_EN, "B"),
    ("Sure.", SAYING_EN, "B"),
    ("奶奶，你的药吃了吗", SAYING_ZH, "A"),
    ("师傅，前面路口靠边停", SAYING_ZH, "A"),
    ("同学们，把书翻到第三十二页", SAYING_ZH, "A"),
    ("欢迎乘坐本次航班，请系好安全带", SAYING_ZH, "A"),
    ("Kids, dinner is ready", SAYING_EN, "A"),
    ("Dad, can I borrow the car tonight", SAYING_EN, "A"),
    ("Attention passengers, the train to", SAYING_EN, "A"),
    ("就", SAYING_ZH, "U"),
    ("火药和指南针", SAYING_ZH, "U"),
    ("And", SAYING_EN, "U"),
    ("gunpowder and the compass", SAYING_EN, "U"),
]


async def evaluate(brain, name, cases, build, labels, show):
    wrong, times = [], []
    by_class = {}
    for heard, context, accepted in cases:
        started = time.perf_counter()
        answer = await brain.choose(build(heard, context), labels, timeout=3.0, default="?")
        times.append((time.perf_counter() - started) * 1000)
        ok = answer in accepted
        hit, total = by_class.get(accepted[0], (0, 0))
        by_class[accepted[0]] = (hit + ok, total + 1)
        if not ok:
            wrong.append((accepted, answer, heard))
    correct = sum(h for h, _ in by_class.values())
    print(f"\n{name}: {correct}/{len(cases)} = {100 * correct / len(cases):.1f}%   "
          f"latency median {statistics.median(times):.0f} ms, max {max(times):.0f} ms")
    for label in labels:
        if label in by_class:
            hit, total = by_class[label]
            print(f"   expected {label}: {hit}/{total}")
    if show:
        for accepted, answer, heard in wrong:
            print(f"   want {accepted} got {answer}: {heard}")
    return wrong


async def main(show):
    config = settings()
    local = Endpoint("local", config.local_url, config.local_model, llm_key(), grammar=True)
    brain = Brain(local)
    await brain.start()
    try:
        turn_wrong = await evaluate(
            brain, "turn decisions", TURN_CASES,
            lambda heard, said: prompts.turn_messages(heard, names=N, assistant_said=said), prompts.TURN_LABELS, show,
        )
        await evaluate(
            brain, "overlap decisions", OVERLAP_CASES,
            lambda heard, saying: prompts.overlap_messages(heard, names=N, assistant_saying=saying),
            prompts.OVERLAP_LABELS, show,
        )
        await evaluate(
            brain, "held-out turn decisions", HELDOUT_TURN,
            lambda heard, said: prompts.turn_messages(heard, names=N, assistant_said=said), prompts.TURN_LABELS, show,
        )
        await evaluate(
            brain, "held-out overlap decisions", HELDOUT_OVERLAP,
            lambda heard, saying: prompts.overlap_messages(heard, names=N, assistant_saying=saying),
            prompts.OVERLAP_LABELS, show,
        )
        early = sum(1 for accepted, answer, _ in turn_wrong if accepted[0] == "W" and answer in "MQT")
        intrude = sum(1 for accepted, answer, _ in turn_wrong if accepted[0] == "I" and answer in "MQT")
        missed = sum(1 for accepted, answer, _ in turn_wrong if accepted[0] in "QT" and answer in "WI")
        print(f"\nturn errors that matter: answered unfinished speech {early}, answered other-directed speech {intrude}, "
              f"held back from a real request {missed}")
    finally:
        await brain.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--show-errors", action="store_true")
    asyncio.run(main(parser.parse_args().show_errors))
