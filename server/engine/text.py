"""Text utilities shared by the turn-taking controller and the speech pipeline.

Everything here is deterministic and model-free: phrase segmentation for
low-latency synthesis, lexical cues for backchannels and explicit interruptions,
an echo test against what the assistant is currently saying, and coarse language
identification by script.
"""

import re
import unicodedata

CJK = r"㐀-䶿一-鿿豈-﫿"
KANA = r"぀-ヿ"
HANGUL = r"가-힯ᄀ-ᇿ"
_WIDE = re.compile(f"[{CJK}{KANA}{HANGUL}]")

LANGUAGES = ("zh", "en", "ja", "ko", "de", "fr", "es", "ru", "it", "pt", "tr", "el", "id", "ms")
LANGUAGE_NAMES = {
    "zh": "中文", "en": "English", "ja": "日本語", "ko": "한국어", "de": "Deutsch", "fr": "français",
    "es": "español", "ru": "русский", "it": "italiano", "pt": "português", "tr": "Türkçe",
    "el": "ελληνικά", "id": "Bahasa Indonesia", "ms": "Bahasa Melayu",
}  # fmt: skip

# ---------------------------------------------------------------- phrase segmentation
_HARD = "。！？!?…\n"
_SOFT = "，,；;：:、—"
_MARKUP = re.compile(r"[*_#`~|>\[\]{}<>]|\\[()\[\]]")
_EMOJI = re.compile(
    "[\U0001f000-\U0001faff\U00002600-\U000027bf\U0001f1e6-\U0001f1ff‍️\U000e0020-\U000e007f]"
)
_THINK = re.compile(r"<think>.*?(</think>|$)", re.S)


def spoken_length(text):
    """Rough articulation units: one per CJK/kana/hangul character, one per Latin word."""
    wide = len(_WIDE.findall(text))
    words = len(re.findall(r"[^\W\d_]+|\d+", _WIDE.sub(" ", text)))
    return wide + words


def clean_for_speech(text):
    """Remove markup a synthesizer would read aloud or stumble on."""
    text = _THINK.sub("", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)  # markdown links
    text = re.sub(r"https?://\S+", "", text)
    text = _EMOJI.sub("", _MARKUP.sub("", text))
    return re.sub(r"[ \t]{2,}", " ", text)


class Phraser:
    """Incrementally cut model output into phrases that can be synthesized right away.

    The first phrase is released at the earliest natural boundary so that speech
    starts quickly. Later phrases are longer so prosody stays natural.
    """

    def __init__(self, first_min=4, first_max=16, later_min=12, later_max=60):
        self.buffer = ""
        self.first = True
        self.first_min, self.first_max = first_min, first_max
        self.later_min, self.later_max = later_min, later_max
        self._in_think = False

    def _boundary(self, index):
        """Is buffer[index] a usable boundary? None means the next character is needed to decide.

        ASCII punctuation only ends a phrase before whitespace, a quote or CJK text,
        so numbers (3.14, 10:30), abbreviations, file names and URLs stay in one piece.
        """
        text, ch = self.buffer, self.buffer[index]
        after = text[index + 1 : index + 2]
        before = text[index - 1 : index]
        closers = "”’」』）)\"'"
        if ch in ".?!,;:":
            if not after:
                return None
            if after in closers or after in ".?!":
                return False
            if not (after.isspace() or _WIDE.match(after)):
                return False
            if ch == ".":
                if before == ".":
                    return True  # the end of an ellipsis
                word = re.search(r"([A-Za-z]+)$", text[:index])
                if word and (len(word[1]) == 1 or word[1].lower() in _ABBREVIATIONS):
                    return False
            return True
        if ch in _HARD or ch in _SOFT:
            if not after:
                return None if ch != "\n" else True
            # Keep closing quotes/brackets and repeated marks with the phrase.
            return not (after in closers or after in "!?！？。…")
        return False

    def feed(self, delta):
        """Add model output. Yields zero or more complete phrases."""
        self.buffer += delta
        out = []
        while True:
            phrase = self._take()
            if phrase is None:
                break
            cleaned = clean_for_speech(phrase).strip()
            if cleaned and re.search(r"[^\W_]", cleaned):
                out.append(cleaned)
                self.first = False
        return out

    def _take(self):
        text = self.buffer
        # Hold back anything inside an unfinished reasoning block.
        open_at = text.find("<think>")
        if open_at != -1:
            close = text.find("</think>", open_at)
            if close == -1:
                if open_at == 0:
                    return None
                text = text[:open_at]
            else:
                self.buffer = text[:open_at] + text[close + 8 :]
                return self._take()
        minimum = self.first_min if self.first else self.later_min
        maximum = self.first_max if self.first else self.later_max
        for index, ch in enumerate(text):
            if ch not in _HARD and ch not in _SOFT and ch != ".":
                continue
            ok = self._boundary(index)
            if ok is None:
                return None
            if not ok:
                continue
            length = spoken_length(text[: index + 1])
            if ch in _HARD or ch == ".":
                if length >= 1:
                    return self._cut(index + 1)
            elif length >= minimum:
                return self._cut(index + 1)
        if spoken_length(text) >= maximum:
            # No punctuation for a long stretch: cut at the last space, or mid-run for CJK.
            limit = len(text) - 1
            space = text.rfind(" ", 0, limit)
            if space > 0 and spoken_length(text[:space]) >= minimum:
                return self._cut(space + 1)
            if _WIDE.match(text[limit - 1 : limit] or "a") and _WIDE.match(text[limit:] or "a"):
                return self._cut(limit)
        return None

    def _cut(self, index):
        phrase, self.buffer = self.buffer[:index], self.buffer[index:]
        return phrase

    def flush(self):
        rest, self.buffer = _THINK.sub("", self.buffer), ""
        cleaned = clean_for_speech(rest).strip()
        return [cleaned] if cleaned and re.search(r"[^\W_]", cleaned) else []


_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "no", "approx", "fig", "inc"}


# ---------------------------------------------------------------- lexical cues
def squash(text):
    """Casefold, strip punctuation and whitespace. Used to compare short utterances."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in text if ch.isalnum())


_BACKCHANNEL_UNITS = (
    "嗯", "恩", "唔", "呃", "额", "哦", "噢", "喔", "啊", "呀", "哎", "诶", "欸", "哈", "嘿", "哼",
    "对", "对的", "对对", "对啊", "对呀", "是", "是的", "是啊", "是呀", "好", "好的", "好吧", "好啊", "好呀", "好嘞",
    "行", "行吧", "可以", "嗯哼", "没错", "明白", "明白了", "知道了", "懂了", "这样", "这样啊", "原来如此", "是吗",
    "真的", "真的吗", "哇", "哇哦", "了解", "收到", "有道理", "确实", "然后呢", "继续", "你说", "你继续",
    "ok", "okay", "k", "yeah", "yea", "yep", "yes", "yup", "uhhuh", "uhuh", "mhm", "mmhm", "mm", "mmm", "hmm", "hm",
    "uh", "um", "oh", "ah", "right", "sure", "isee", "gotit", "gotcha", "cool", "nice", "wow", "really", "true",
    "exactly", "indeed", "alright", "fine", "great", "goon", "ohokay", "ohisee", "ohreally", "isthatso", "makessense",
    "はい", "うん", "ええ", "そう", "そうですね", "なるほど", "へえ", "네", "예", "응", "그래", "아", "ja", "genau",
    "oui", "daccord", "si", "vale", "claro", "да", "ага", "угу", "sì", "sim", "evet", "tamam", "ναι", "ya", "iya", "oke",
)  # fmt: skip
_BACKCHANNEL = re.compile("(?:" + "|".join(sorted(map(re.escape, _BACKCHANNEL_UNITS), key=len, reverse=True)) + ")+")

_STOP_CUES = re.compile(
    r"等一?下|等等|等会儿?|稍等|慢着|停一?下|停停|停止|别说了|不要说了|不用说了|先别说|别讲了|闭嘴|安静|住口|够了|"
    r"打断一?下|打住|不对|不是|错了|说错了|我说错|不是这个|换个话题|换一个|听我说|我想问|我问的是|我的意思是|"
    r"先不说|算了|好了好了|可以了|行了|停|"
    r"\b(?:stop|wait|hold on|hang on|shut up|be quiet|pause|one moment|one second|just a (?:sec|second|moment)|"
    r"excuse me|sorry to interrupt|let me (?:stop|interrupt)|no no|never ?mind|that's (?:enough|not)|"
    r"actually|i mean|i meant|what i (?:meant|asked))\b",
    re.I,
)
_PURE_STOP = re.compile(
    r"(?:请|你|先|快|好了|行了|ok|okay|please|just)*"
    r"(?:等一?下|等等|稍等|慢着|停一?下|停停|停止|停|别说了|不要说了|不用说了|别讲了|闭嘴|安静|够了|打住|可以了|行了|好了|"
    r"不对|不是|错了|不不|"
    r"stop|wait|holdon|hangon|shutup|bequiet|pause|thatsenough|enough|nono|no)+"
    r"(?:吧|啦|了|一下|please|talking|speaking|it|now|there)*"
)


def is_backchannel(text):
    """True for short listener acknowledgements that should not take the floor."""
    flat = squash(text)
    if not flat:
        return True  # no words at all: a cough, a laugh or noise
    if len(flat) > 14:
        return False
    return bool(_BACKCHANNEL.fullmatch(flat))


def has_stop_cue(text):
    """An explicit request for the floor, even when very short."""
    return bool(_STOP_CUES.search(text))


def is_pure_stop(text):
    """The user only asked the assistant to stop talking and gave no new request."""
    return bool(_PURE_STOP.fullmatch(squash(text)))


def echo_ratio(heard, speaking):
    """How much of `heard` is explained by text the assistant is saying right now (0..1).

    Loudspeaker leakage comes back as a noisy copy of the assistant's own words.
    Compare character bigrams so small recognition errors do not hide the match.
    """
    a, b = squash(heard), squash(speaking)
    if len(a) < 2 or len(b) < 2:
        return 0.0
    if a in b:
        return 1.0
    grams = {b[i : i + 2] for i in range(len(b) - 1)}
    mine = [a[i : i + 2] for i in range(len(a) - 1)]
    return sum(g in grams for g in mine) / len(mine)


# ---------------------------------------------------------------- language by script
def detect_language(text, default="zh"):
    """Coarse script-based guess. Latin-script languages need the recognizer's own label."""
    if not text:
        return default
    counts = {
        "zh": len(re.findall(f"[{CJK}]", text)),
        "ja": len(re.findall(f"[{KANA}]", text)),
        "ko": len(re.findall(f"[{HANGUL}]", text)),
        "ru": len(re.findall(r"[Ѐ-ӿ]", text)),
        "el": len(re.findall(r"[Ͱ-Ͽ]", text)),
        "en": len(re.findall(r"[A-Za-z]{2,}", text)),
    }
    if counts["ja"] >= 2 or (counts["ja"] and counts["zh"]):
        return "ja"
    best = max(counts, key=counts.get)
    if not counts[best]:
        return default
    # A few Latin words inside a Chinese sentence (brand names, units) stay Chinese.
    if best == "en" and counts["zh"] >= counts["en"]:
        return "zh"
    return best


_HAN = {"zh", "yue", "ja"}  # written with Chinese characters
_NON_LATIN = _HAN | {"ko", "ru", "el"}


def spoken_language(label, text, previous=""):
    """The recognizer's language label, unless the transcript plainly contradicts it.

    `previous` is the language of the speaker's last turn. Two or three words are not enough to tell
    Latin-script languages apart, so such a short turn stays in the language of the conversation.
    """
    guess = detect_language(text, default="")
    if not label or not guess:
        return label or guess or previous
    if guess == "en":  # Latin letters
        words = len(re.findall(r"[^\W\d_]{2,}", text))
        before = previous if previous and previous not in _NON_LATIN else ""
        if label in _NON_LATIN:  # one or two borrowed words ("OK", a brand name) do not make a Chinese speaker English
            return (before or "en") if words >= 3 else label
        return before if before and words <= 3 else label
    if guess == "zh":  # Chinese characters without kana
        return label if label in _HAN else "zh"
    return guess  # kana, hangul, Cyrillic and Greek name their language themselves


def ends_incomplete(text):
    """Cheap lexical hint that the speaker is mid-thought. The semantic model has the final say."""
    tail = re.sub(r"[\s。.!！?？]+$", "", text)
    return bool(
        re.search(
            r"(?:因为|如果|所以|但是|可是|然后|而且|或者|还有|比如|就是|那个|这个|的话|以及|并且|虽然|不过|等于|乘以|除以|加上|减去|"
            r"首先|其次|接着|另外|我想|我觉得|我要|帮我|请你|关于|对于|嗯|呃|额|和|跟|与|把|被|让|给|在|是|的|[，、：,:;；—])$|"
            r"\b(?:and|or|but|so|because|if|when|while|that|which|the|a|an|to|of|for|with|about|is|are|was|"
            r"my|your|i|um|uh|like|then|also)$",
            tail,
            re.I,
        )
    )


_FRESH_TOPIC = re.compile(
    r"新闻|天气|气温|下雨|下雪|股价|股票|股市|行情|汇率|油价|金价|比分|赛果|比赛结果|上映|票房|热搜|路况|航班|快递|物流|订单|"
    r"\b(?:news|weather|forecast|stock price|share price|exchange rate|score|latest|right now|today's|headlines)\b",
    re.I,
)
_FRESH_TIME = re.compile(
    r"(?:今天|昨天|昨晚|明天|现在|目前|最近|最新|实时|刚刚).{0,12}(?:多少|怎么样|如何|什么|哪些|结果|消息|情况)"
)
# "How was your day" is small talk about a person, not a question about the world.
_PERSONAL = re.compile(r"过得|心情|感觉|身体|[你我您](?:今天|昨天|昨晚|最近|现在)|(?:今天|昨天|昨晚|最近|现在)[你我您]")
_DECLINE = re.compile(
    r"转接|(?:没法|无法|不能|没办法).{0,14}(?:联网|实时|查|订|操作|告诉|确认|获取|提供)|"
    r"(?:不清楚|不知道|不确定|没法知道).{0,8}(?:今天|现在|几点|星期|几号|日期|时间)|"
    r"\btransfer\b|real-time|internet access|don't have access|can't (?:access|provide|look|check|browse)",
    re.I,
)


def needs_fresh(text):
    """The question is about the present state of the world, which only a search or a tool can answer."""
    if _FRESH_TOPIC.search(text):
        return True
    return bool(_FRESH_TIME.search(text)) and not _PERSONAL.search(text)


def declines(text):
    """The offline model says it cannot do this itself (or emitted the hand-over marker)."""
    return bool(_DECLINE.search(text))
