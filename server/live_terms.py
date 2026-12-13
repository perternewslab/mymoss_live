"""Bounded vocabulary bias for spoken maths. Never rewrite a child's answer freely."""

import json
import re
from functools import cache

from . import local_audio

# Protect numbers, relations, operations and common grammatical words in both directions.
PROTECTED = frozenset(
    "零〇一二两三四五六七八九十百千万亿半双几多点分之加减乘除和差积商等大小高低正负对错是非没有不"
    "无也就都的地得在还或与又比更最把让给为我你他她它那这到再才可要了呢吗啊吧很会个只次边上下左右"
)


@cache
def readings():
    # Reuse the voice model's pronunciations, including tone. No external dictionaries.
    result = {}
    with (local_audio.BASE / local_audio.TTS / "lexicon.txt").open(encoding="utf-8") as lexicon:
        for line in lexicon:
            if len(line) > 3 and "\u4e00" <= line[0] <= "\u9fff" and line[1] == " ":
                result[line[0]] = line[2:].strip()
    return result


def lesson(prompt):
    try:
        data = json.loads(prompt.rsplit("\n", 1)[-1])
        if data["subject"] == "math" and data["language"] == "zh-CN":
            return data["question"], data["question"] + " " + data["reference"]
    except (KeyError, TypeError, ValueError):
        pass
    return "", ""


def variants(text, vocab, phonetics):
    """At most one character, supported by a neighbouring term from the same card."""
    choices = [text]
    if not vocab or len(text) > 100:
        return choices
    candidates = sorted((set(vocab) & phonetics.keys()) - PROTECTED)
    # Allow a pair of terms joined by a connective instead of an operator.
    join = re.compile(r"[与和或及跟乘除加减×÷+、]")
    pairs = join.sub("", vocab)
    for i, char in enumerate(text):
        if char in vocab or char in PROTECTED or char not in phonetics:
            continue
        before = join.sub("", text[:i])[-1:]
        after = join.sub("", text[i + 1 :])[:1]
        for term in candidates:
            in_phrase = (before in phonetics and before + term in pairs) or (
                after in phonetics and term + after in pairs
            )
            if in_phrase and phonetics[term] == phonetics[char]:
                choices.append(text[:i] + term + text[i + 1 :])
                if len(choices) == 6:
                    return choices
    return choices
