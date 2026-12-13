"""Use the web page the way a person would, in headless Chromium, against a running gateway.

    deploy/gpu.sh tunnel &                                   # gateway on http://127.0.0.1:18770
    python -m tools.browser_check "$(deploy/gpu.sh open | tail -1)"

Needs one optional package that is not in the project requirements:
`pip install playwright && playwright install chromium`.

The browser gets a fake microphone that plays fixed questions from the
evaluation corpus. The script reports what a person would notice: the page
loads without script errors; voices and languages are listed; a typed message
is answered with captions and audible speech; two spoken questions are
transcribed and answered and the latency badge appears; changing the voice
works; on a second visit, which needs no new link, the interpreter tab
translates speech into English.
"""

import argparse
import json
import tempfile
import wave
from pathlib import Path

import numpy as np
import soxr

from tools.duplex import corpus, scenarios

SPOKEN = [scenarios._LATENCY[0], scenarios._LATENCY[1]]
SOURCE = scenarios._INTERPRET["interpret_zh_en"][1][1]
TYPED = "请用一句话介绍月亮。"

# Counts the audio the page really hands to the sound card, without changing what it does.
PROBE = """
window.__played = 0
const start = AudioBufferSourceNode.prototype.start
AudioBufferSourceNode.prototype.start = function (...args) {
  window.__played += this.buffer ? this.buffer.duration : 0
  return start.apply(this, args)
}
"""


def microphone(path, parts):
    """A 48 kHz WAV for Chromium's fake capture device: clips (16 kHz PCM) and pauses in seconds."""
    pcm = b"".join(corpus.silence(part) if isinstance(part, (int, float)) else part for part in parts)
    samples = soxr.resample(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768, corpus.RATE, 48000)
    with wave.open(str(path), "wb") as handle:
        handle.setparams((1, 2, 48000, 0, "NONE", ""))
        handle.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


def launch(play, recording):
    return play.chromium.launch(
        args=[
            "--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-audio-capture={recording}%noloop",
            "--autoplay-policy=no-user-gesture-required",
        ]
    )


def texts(page, mine):
    selector = "#log article.mine div" if mine else "#log article:not(.mine) div"
    return [text.strip() for text in page.locator(selector).all_inner_texts() if text.strip()]


def wait_for(page, condition, seconds, what):
    try:
        page.wait_for_function(condition, timeout=seconds * 1000)
        return True
    except Exception:
        print("timed out waiting for", what)
        return False


def conversation(play, link, folder):
    recording = Path(folder) / "talk.wav"
    microphone(recording, [2.0, corpus.speech(*SPOKEN[0]), 9.0, corpus.speech(*SPOKEN[1]), 30.0])
    browser = launch(play, recording)
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.add_init_script(PROBE)
    page.goto(link)
    report = {}
    # 1. a typed message: connects, lists voices, answers with captions and sound
    page.fill("#message", TYPED)
    page.click("#send")
    wait_for(page, "() => document.querySelectorAll('#log article:not(.mine)').length >= 1", 30, "typed reply")
    wait_for(page, "() => !document.querySelector('#interrupt') || document.querySelector('#interrupt').hidden", 40, "reply end")
    report["typed_reply"] = (texts(page, False) or [""])[-1]
    report["typed_reply_audio_s"] = round(page.evaluate("window.__played"), 1)
    report["voices"] = page.locator("#speaker option").count()
    report["languages"] = page.locator("#language option").count() - 1
    # 2. another voice, applied while connected
    page.click("#settings")
    second = page.locator("#speaker option").nth(1).get_attribute("value")
    page.select_option("#speaker", second)
    page.click("#options button.primary")
    # 3. the microphone: two questions spoken by the fake device
    before = page.evaluate("window.__played")
    page.click("#voice")
    wait_for(page, "() => document.querySelectorAll('#log article.mine').length >= 3", 60, "both spoken turns")
    wait_for(page, "() => document.querySelectorAll('#log article:not(.mine)').length >= 3", 30, "both spoken replies")
    wait_for(page, "() => !document.querySelector('#interrupt') || document.querySelector('#interrupt').hidden", 40, "reply end")
    report["heard"] = texts(page, True)[1:]
    report["spoken_replies"] = texts(page, False)[1:]
    report["spoken_reply_audio_s"] = round(page.evaluate("window.__played") - before, 1)
    report["latency_badge"] = page.inner_text("#latency") if page.is_visible("#latency") else ""
    report["voice_used"] = second
    report["notice"] = page.inner_text("#notice") if page.is_visible("#notice") else ""
    page.click("#end")
    page.wait_for_timeout(800)
    report["page_errors"] = errors
    state = page.context.storage_state()  # the login cookie: a returning visitor needs no new link
    browser.close()
    return report, state


def interpretation(play, origin, state, folder):
    recording = Path(folder) / "interpret.wav"
    microphone(recording, [2.0, corpus.speech(*SOURCE), 30.0])
    browser = launch(play, recording)
    page = browser.new_context(storage_state=state).new_page()
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.add_init_script(PROBE)
    page.goto(origin)
    page.click("#translate")
    page.click("#voice")
    wait_for(page, "() => document.querySelectorAll('#log article:not(.mine)').length >= 1", 60, "translation")
    page.wait_for_timeout(9000)
    report = {
        "source": " ".join(texts(page, True)),
        "translation": " ".join(texts(page, False)),
        "audio_s": round(page.evaluate("window.__played"), 1),
        "notice": page.inner_text("#notice") if page.is_visible("#notice") else "",
        "page_errors": errors,
    }
    browser.close()
    return report


def main(link):
    from playwright.sync_api import sync_playwright

    with tempfile.TemporaryDirectory() as folder, sync_playwright() as play:
        talk, state = conversation(play, link, folder)
        report = {"conversation": talk, "interpretation": interpretation(play, link.split("#")[0], state, folder)}
    print(json.dumps(report, ensure_ascii=False, indent=1))
    ok = (
        not talk["page_errors"]
        and talk["typed_reply"]
        and talk["typed_reply_audio_s"] > 0.5
        and len(talk["heard"]) >= 2
        and len(talk["spoken_replies"]) >= 2
        and talk["voices"] >= 2
        and report["interpretation"]["translation"]
        and not report["interpretation"]["page_errors"]
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("link", help="the one-time login link printed by deploy/gpu.sh open")
    main(parser.parse_args().link)
