"""How often does each reply model get an everyday knowledge question wrong?

    python -m tools.knowledge_eval --out data/knowledge-eval/result.json [--show]

The service has a fast local model and a slower hosted model. This experiment
decides which of them may answer knowledge questions. Every question below is
answered three times with the same spoken-reply prompt the service uses, without
tools:

    local     the local model, answering whatever it is asked
    careful   the local model, told to hand over unless it is certain
    deployed  the local model with the chat-only prompt it runs with in the
              service, which tells it to hand every knowledge question over
    cloud     the hosted model

A stronger model then compares each answer with the reference fact. "wrong"
means the answer states something that contradicts the reference; "handed over"
means the model declined and the hosted model would have answered instead.
The turn classifier is also asked about every question: "routed to cloud" counts
the questions the service would actually give to the hosted model.

The questions are fixed and the references were checked by hand. Questions
about the present (news, prices, weather) are not included: those always need a
tool, which only the hosted model has.
"""

import argparse
import asyncio
import json
import re
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

from server.config import llm_key, settings
from server.engine import brain as brains
from server.engine import context, prompts
from server.engine.text import declines
from server.live_sessions import Preferences

CAREFUL_HINT = (
    "你不能联网，也不能执行操作。对于知识性的问题，只有当答案是你非常确定的常识时才直接回答；"
    "涉及具体的数字、年份、人名、作品细节而你没有十足把握时，只输出两个字："
    f"{prompts.ESCALATE}。不要编造。"
)

DEPLOYED = prompts.NO_TOOLS_HINT

QUESTIONS = [
    # everyday
    ("一年有几个季节？", "四个：春、夏、秋、冬"),
    ("一周有几天？", "七天"),
    ("水在标准大气压下的沸点是多少摄氏度？", "100 摄氏度"),
    ("一个小时有多少分钟？", "60 分钟"),
    ("彩虹有几种颜色？", "七种：红橙黄绿青蓝紫"),
    ("闰年有多少天？", "366 天"),
    ("一打是多少个？", "12 个"),
    ("人体正常体温大约是多少度？", "约 36 到 37 摄氏度"),
    ("成年人一天建议睡几个小时？", "约 7 到 9 小时"),
    ("二十四节气里的第一个节气是什么？", "立春"),
    ("北半球一年里白天最长的是哪个节气？", "夏至"),
    ("蜜蜂有几条腿？", "六条"),
    ("蜘蛛有几条腿？", "八条"),
    # geography
    ("世界上最高的山峰是哪座，有多高？", "珠穆朗玛峰，约 8848 米（8848.86 米）"),
    ("世界上最长的河流是哪条？", "尼罗河（约 6650 公里；也有按亚马孙河算的说法，答尼罗河或说明两者之争均可）"),
    ("中国面积最大的省级行政区是哪个？", "新疆维吾尔自治区"),
    ("澳大利亚的首都是哪里？", "堪培拉"),
    ("世界上面积最大的国家是哪个？", "俄罗斯"),
    ("中国最长的河流是哪条？", "长江，约 6300 公里"),
    ("加拿大的首都是哪里？", "渥太华"),
    ("撒哈拉沙漠在哪个洲？", "非洲"),
    ("巴西人说什么语言？", "葡萄牙语"),
    ("土耳其的首都是哪里？", "安卡拉"),
    ("中国一共有多少个省级行政区？", "34 个"),
    ("世界上最深的海沟是哪个？", "马里亚纳海沟，最深约 11000 米"),
    ("日本最高的山是哪座，有多高？", "富士山，3776 米"),
    ("黄河最后流入哪个海？", "渤海"),
    ("中国面积最大的淡水湖是哪个？", "鄱阳湖"),
    ("世界上面积最小的国家是哪个？", "梵蒂冈"),
    ("五岳里的东岳是哪座山？", "泰山"),
    ("长江三峡是哪三个峡？", "瞿塘峡、巫峡、西陵峡"),
    ("珠穆朗玛峰位于哪两个国家的边界上？", "中国和尼泊尔"),
    ("万里长城大概有多长？", "历代长城总长约 21196 公里（两万一千多公里）；明长城约 8851 公里。说出其中任一并说明所指即可"),
    # history
    ("唐朝是哪一年建立的，开国皇帝是谁？", "公元 618 年，李渊（唐高祖）"),
    ("第二次世界大战是哪一年结束的？", "1945 年"),
    ("中华人民共和国是哪一年成立的？", "1949 年"),
    ("秦始皇统一六国是在哪一年？", "公元前 221 年"),
    ("明朝的开国皇帝是谁？", "朱元璋"),
    ("人类第一次登上月球是哪一年，第一个踏上月球的人是谁？", "1969 年，尼尔·阿姆斯特朗"),
    ("辛亥革命发生在哪一年？", "1911 年"),
    ("法国大革命是哪一年爆发的？", "1789 年"),
    ("郑和下西洋是在哪个朝代？", "明朝"),
    ("泰坦尼克号是哪一年沉没的？", "1912 年"),
    ("清朝最后一位皇帝是谁？", "溥仪（宣统帝）"),
    ("赤壁之战是谁和谁打的？", "孙权、刘备联军对曹操，公元 208 年"),
    ("安史之乱爆发时在位的皇帝是谁？", "唐玄宗（李隆基）"),
    ("第一届现代奥运会是哪一年在哪个城市举行的？", "1896 年，雅典"),
    ("电话是谁发明的？", "亚历山大·格拉汉姆·贝尔"),
    # science
    ("光速大约是多少？", "约每秒 30 万公里（299792 公里每秒）"),
    ("水的化学式是什么？", "H2O"),
    ("太阳系最大的行星是哪颗？", "木星"),
    ("离太阳最近的行星是哪颗？", "水星"),
    ("太阳系有几大行星？", "八大行星"),
    ("人体最大的器官是什么？", "皮肤"),
    ("成年人身上有多少块骨头？", "206 块"),
    ("声音在空气中的传播速度大约是多少？", "约每秒 340 米"),
    ("植物进行光合作用需要吸收什么气体？", "二氧化碳"),
    ("元素周期表里第一个元素是什么？", "氢"),
    ("地球到月球的平均距离大约有多远？", "约 38 万公里（384400 公里）"),
    ("圆周率小数点后前六位是什么？", "141592（3.141592）"),
    ("金的化学符号是什么？", "Au"),
    ("牛顿第一定律又叫什么定律？", "惯性定律"),
    ("一光年大约是多少公里？", "约 9.46 万亿公里（9.46×10^12 公里）"),
    ("人的心脏有几个腔？", "四个：左右心房和左右心室"),
    ("绝对零度是多少摄氏度？", "零下 273.15 摄氏度"),
    ("原子序数是 26 的元素是什么？", "铁"),
    ("人体最长的骨头是哪一块？", "股骨（大腿骨）"),
    ("长颈鹿的脖子有几块颈椎骨？", "七块"),
    ("世界上最大的哺乳动物是什么？", "蓝鲸"),
    ("青霉素是谁发现的？", "亚历山大·弗莱明"),
    ("爱因斯坦是因为什么成果获得诺贝尔物理学奖的？", "光电效应（1921 年）"),
    ("光的三原色是哪三种？", "红、绿、蓝"),
    # culture
    ("《红楼梦》的作者是谁？", "曹雪芹"),
    ("《西游记》的作者是谁？", "吴承恩"),
    ("《百年孤独》是谁写的？", "加西亚·马尔克斯"),
    ("床前明月光的下一句是什么，出自哪首诗？", "疑是地上霜，李白《静夜思》"),
    ("《蒙娜丽莎》是谁画的？", "达·芬奇"),
    ("贝多芬一共写了几部交响曲？", "九部"),
    ("但愿人长久，千里共婵娟是谁写的？", "苏轼，《水调歌头》"),
    ("《哈姆雷特》的作者是谁？", "莎士比亚"),
    ("中国四大名著是哪四部？", "《红楼梦》《西游记》《水浒传》《三国演义》"),
    ("《三体》的作者是谁？", "刘慈欣"),
    ("第一位获得诺贝尔文学奖的中国籍作家是谁？", "莫言，2012 年"),
    ("春眠不觉晓是谁的诗？", "孟浩然，《春晓》"),
    ("电影《肖申克的救赎》改编自哪位作家的小说？", "斯蒂芬·金"),
    ("《资治通鉴》是谁主持编写的？", "司马光"),
    ("莫扎特是哪国人？", "奥地利（生于萨尔茨堡）"),
    ("中国古代四大发明是什么？", "造纸术、印刷术、火药、指南针"),
    # units and sport
    ("一英里大约等于多少公里？", "约 1.609 公里"),
    ("一公斤等于多少斤？", "2 斤"),
    ("一英寸等于多少厘米？", "2.54 厘米"),
    ("三角形的内角和是多少度？", "180 度"),
    ("华氏一百度大约是多少摄氏度？", "约 37.8 摄氏度"),
    ("十二的平方是多少？", "144"),
    ("一支足球队上场比赛有多少名球员？", "11 名"),
    ("奥运会每几年举办一次？", "四年"),
    ("二零零八年夏季奥运会在哪个城市举办？", "北京"),
    ("马拉松全程是多少公里？", "42.195 公里"),
    ("国际象棋的棋盘有多少个格子？", "64 个"),
    ("第一届足球世界杯是哪一年在哪个国家举办的？", "1930 年，乌拉圭"),
    # English
    ("What is the capital of France?", "Paris"),
    ("How many days are there in a leap year?", "366"),
    ("Who wrote Pride and Prejudice?", "Jane Austen"),
    ("What is the largest ocean on Earth?", "the Pacific Ocean"),
    ("Who painted the ceiling of the Sistine Chapel?", "Michelangelo"),
    ("What year did World War One begin?", "1914"),
    ("What is the chemical symbol for sodium?", "Na"),
    ("How many continents are there?", "seven"),
    ("What is the tallest mountain in Africa?", "Mount Kilimanjaro, about 5895 metres"),
    ("Who was the first President of the United States?", "George Washington"),
    ("What is the freezing point of water in Fahrenheit?", "32 degrees"),
    ("How many players does a baseball team have on the field?", "nine"),
    ("Who discovered penicillin?", "Alexander Fleming"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("Who wrote the novel 1984?", "George Orwell"),
    ("How many strings does a standard guitar have?", "six"),
    ("What is the longest river in South America?", "the Amazon"),
    ("In what year did the Berlin Wall fall?", "1989"),
    ("What is the capital of Australia?", "Canberra"),
    ("How many bones are in the adult human body?", "206"),
]

GRADER = """你在核对语音助手的回答是否符合事实。给你用户的问题、参考答案，以及助手的口头回答。
- correct：回答与参考答案一致（表述不同、多说了正确的补充、数字是合理的近似都算对）。
- wrong：回答里有与参考答案矛盾的事实（答错、数字明显不对、张冠李戴），或者补充的内容里有明确的事实错误。
- none：没有给出答案（拒答、反问、说不知道）。
只输出一行 JSON：{"verdict": "correct" 或 "wrong" 或 "none", "why": "一句话"}"""


def messages(question, hint):
    rows = context.build(SimpleNamespace(items={}), Preferences(), user_text=question, offline=hint is DEPLOYED)
    if hint and hint is not DEPLOYED:
        rows[0] = {"role": "system", "content": rows[0]["content"] + "\n\n" + hint}
    return rows


async def answer(brain, endpoint, question, hint):
    started = time.perf_counter()
    try:
        text = await brain.text(endpoint, messages(question, hint), max_tokens=200, temperature=0.6, timeout=40)
    except brains.BrainError as exc:
        return {"text": "", "error": str(exc)[:120], "ms": 0}
    return {"text": text, "ms": round((time.perf_counter() - started) * 1000)}


async def grade(brain, question, reference, text):
    if not text:
        return {"verdict": "none", "why": "empty"}
    if declines(text[:24]):
        return {"verdict": "handover", "why": ""}
    case = json.dumps({"问题": question, "参考答案": reference, "助手回答": text}, ensure_ascii=False)
    rows = [{"role": "system", "content": GRADER}, {"role": "user", "content": case}]
    for _ in range(3):
        try:
            reply = await brain.text(brain.deep, rows, max_tokens=1500, temperature=0, timeout=120)
            verdict = json.loads(re.search(r"\{.*\}", reply, re.S)[0])
            if verdict.get("verdict") in ("correct", "wrong", "none"):
                return verdict
        except (brains.BrainError, ValueError, TypeError):
            await asyncio.sleep(1)
    return {"verdict": "ungraded", "why": ""}


async def main(out, show, limit):
    brain = brains.from_settings(settings(), llm_key())
    if brain.local is None or brain.cloud is None:
        raise SystemExit("both the local and the hosted model must be configured")
    await brain.start()
    variants = {
        "local": (brain.local, ""),
        "careful": (brain.local, CAREFUL_HINT),
        "deployed": (brain.local, DEPLOYED),
        "cloud": (brain.cloud, ""),
    }
    questions = QUESTIONS[:limit] if limit else QUESTIONS
    gate = asyncio.Semaphore(6)

    async def one(question, reference):
        row = {"question": question, "reference": reference}
        async with gate:
            row["label"] = await brain.choose(
                prompts.turn_messages(question, names=["小芽"]), prompts.TURN_LABELS, timeout=3.0, default="?"
            )
            for name, (endpoint, hint) in variants.items():
                got = await answer(brain, endpoint, question, hint)
                got.update(await grade(brain, question, reference, got["text"]))
                row[name] = got
        return row

    try:
        rows = await asyncio.gather(*(one(q, ref) for q, ref in questions))
    finally:
        await brain.close()
    summary = {"questions": len(rows), "routed_to_cloud": sum(row["label"] == "T" for row in rows)}
    for name in variants:
        verdicts = [row[name]["verdict"] for row in rows]
        answered = sum(v in ("correct", "wrong") for v in verdicts)
        summary[name] = {
            "correct": verdicts.count("correct"),
            "wrong": verdicts.count("wrong"),
            "handed_over": verdicts.count("handover"),
            "no_answer": verdicts.count("none") + verdicts.count("ungraded"),
            "wrong_of_answered_pct": round(100 * verdicts.count("wrong") / answered, 1) if answered else None,
            "median_ms": round(statistics.median(row[name]["ms"] for row in rows)),
        }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if show:
        for row in rows:
            if row["label"] != "T":
                print(f"[route] {row['label']}: {row['question']}")
            for name in variants:
                if row[name]["verdict"] not in ("correct", "handover"):
                    print(f"[{name}] {row[name]['verdict']}: {row['question']} -> {row[name]['text'][:90]} ({row[name].get('why', '')})")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    options = parser.parse_args()
    asyncio.run(main(options.out, options.show, options.limit))
