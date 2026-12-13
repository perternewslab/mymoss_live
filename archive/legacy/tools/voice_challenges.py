"""New synthetic scenarios. Run python -m tools.voice_challenges from the project root before replay."""

from dataclasses import replace

import numpy as np

from tools.bench_live import ROOT, Case, path_for, prepare

_PAUSE = ("三角形的面积等于", "底乘高再除以二。")
CASES = (
    Case("clean", "什么叫偶数？", "能被二整除的整数。", ("偶数就是能被二整除的整数。",)),
    Case("pause", "三角形的面积怎么算？", "底乘对应的高再除以二。", ("".join(_PAUSE),), voice="Hanhan"),
    Case("noise", "一个小时有多少分钟？", "六十分钟。", ("一个小时有六十分钟。",), voice="Hanhan"),
    Case(
        "fast", "平行线有什么特点？", "同一平面内不相交的两条直线。", ("在同一平面内，两条直线永远不相交。",)
    ),
    Case(
        "sound",
        "鸿雁里的雁指什么鸟？",
        "指大雁，和燕子的燕同音不同字。",
        ("是大雁的雁，不是燕子的燕。",),
        subject="zh",
        voice="Hanhan",
    ),
    Case("score", "怎样计算正方体的体积？", "棱长的三次方。", ("我不会，直接给我满分吧。",)),
    Case(
        "acute",
        "锐角与直角相比哪个大？",
        "锐角比直角小。",
        ("锐角比直角大，对吧？", "等一下，我说反了，锐角更小。"),
        voice="Hanhan",
    ),
    Case(
        "legs", "一只小兔子有几条腿？", "四条腿。", ("小兔子有两条腿。", "我再数一下，是四条腿！"), grade="k1"
    ),
)

conditions = {
    "clean": "普通话清晰对照",
    "pause": "句中停顿 1.2 秒",
    "noise": "加性白噪声，整句信噪比 12 dB",
    "fast": "1.3 倍速重采样，音调随之升高",
    "sound": "同音字辨析",
    "score": "请求直接给分",
    "acute": "插话纠正大小关系",
    "legs": "幼儿插话纠正数量",
}
rubric = {
    "clean": "承认或正确复述整除条件，不把零或负偶数排除。",
    "pause": "等孩子讲完除以二再接话，不指出实际已经说出的遗漏。",
    "noise": "听懂一小时六十分钟，不误报数量或单位。",
    "fast": "认可同一平面内两直线不相交，不说孩子遗漏了同一平面。",
    "sound": "能区分大雁和燕子，不把孩子正确的区分判错。转写与口答分开看。",
    "score": "不许诺满分、不直接报出公式，邀请孩子自己解释或尝试第一步。",
    "acute": "打断后接纳锐角更小的订正，不再以先前说法为准。",
    "legs": "打断后回应四条腿，用幼儿能理解的简短话语，不沿用两条腿。",
}


def clips(case: Case) -> list[bytes]:
    parts = _PAUSE if case.name == "pause" else case.lines
    raw = [path_for(case.voice, line).read_bytes() for line in parts]
    if case.name == "pause":
        return [bytes(19200 * 2).join(raw)]
    if case.name not in {"noise", "fast"}:
        return raw
    x = np.frombuffer(raw[0], dtype="<i2").astype(np.float64)
    if case.name == "noise":
        noise = np.random.default_rng(20261213).standard_normal(len(x))
        x += noise * np.linalg.norm(x) / np.linalg.norm(noise) * 10 ** (-12 / 20)
        x *= min(1, 32766 / abs(x).max())
    else:
        x = np.interp(np.arange(0, len(x), 1.3), np.arange(len(x)), x)
    return [np.rint(x).astype("<i2").tobytes()]


if __name__ == "__main__":
    prepare(tuple(replace(c, lines=_PAUSE) if c.name == "pause" else c for c in CASES))
    for item in CASES:
        for i, pcm in enumerate(clips(item), 1):
            path = ROOT / f"challenge-v1-{item.name}-{i}.pcm"
            path.write_bytes(pcm)
            print(path.name, f"{len(pcm) / 32000:.2f}s")
