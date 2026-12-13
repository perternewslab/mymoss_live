"""Opt-in local model smoke test. Use --minimal to test fallback without models or devices."""

import argparse
import base64
import os
import re
import secrets
import socket
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from playwright.sync_api import expect, sync_playwright

from server import speech
from server.live_gateway import create_app
from tools import bench_live


@asynccontextmanager
async def minimal_engine(prompt):
    from server.live_sessions import error
    from tests.test_live_gateway import FakeSession

    class AudioSession(FakeSession):
        async def media(self, frame):
            return [error("unsupported_control")]

    session = AudioSession(prompt)
    try:
        yield session
    finally:
        await session.close()


def open_launcher(page, launcher):
    page.goto(launcher.as_uri())
    # A file launcher redirects before the page module consumes the one-time code.
    page.wait_for_function(
        "() => location.protocol === 'http:' && document.readyState === 'complete' && !location.hash",
        timeout=10000,
    )


def exercise_minimal(browser, launcher):
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    open_launcher(page, launcher)
    loc = page.locator
    loc("#settings").click()
    loc("#speaker").select_option("local-david")
    page.get_by_role("button", name="应用设置").click()
    for i in range(2):
        loc("#message").fill("你好")
        loc("#send").click()
        expect(loc("#log article:not(.mine)")).to_have_count(i + 1)
        expect(loc("#interrupt")).to_be_hidden()
    expect(loc("#webcam")).to_be_disabled()
    expect(loc("#share")).to_be_disabled()
    expect(loc("#upload")).to_be_enabled()
    loc("#settings").click()
    expect(loc("#speaker")).to_have_value("local-melo")
    expect(loc("#speaker option[value=local-david]")).to_be_disabled()
    expect(loc("#speaker option[value=local-melo]")).to_be_enabled()
    page.get_by_role("button", name="应用设置").click()
    loc("#end").click()
    assert not errors, errors


def exercise(browser, launcher):
    page = browser.new_page(viewport={"width": 1250, "height": 820})
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.add_init_script("""
        const getMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
        window.tracks = [];
        navigator.mediaDevices.getUserMedia = async options => {
            if (options.audio) {
                const ctx = new AudioContext()
                const mic = ctx.createMediaStreamDestination()
                tracks.push(...mic.stream.getTracks())
                window.say = async raw => {
                    await ctx.resume()
                    const source = ctx.createBufferSource()
                    const bytes = Uint8Array.from(atob(raw), c => c.charCodeAt(0))
                    source.buffer = await ctx.decodeAudioData(bytes.buffer)
                    source.connect(mic)
                    source.start()
                }
                return mic.stream
            }
            const stream = await getMedia(options);
            tracks.push(...stream.getTracks());
            return stream;
        };
    """)
    open_launcher(page, launcher)
    loc = page.locator
    expect(loc("#title")).to_be_visible()
    assert page.evaluate("!location.hash && !tracks.length")
    loc("#settings").click()
    loc("#pace").select_option("cautious")
    page.get_by_role("button", name="应用设置").click()
    loc("#message").fill("三加二是多少？只回答结果。")
    loc("#send").click()
    expect(loc("#log article:not(.mine)")).to_be_visible(timeout=40000)
    expect(loc("#interrupt")).to_be_hidden(timeout=20000)
    assert page.evaluate("!tracks.length")
    loc("#webcam").click()
    expect(loc("#preview")).to_be_visible(timeout=10000)
    loc("#watch").click()
    loc("#condition").fill("出现积木")
    page.get_by_role("button", name="设置提醒").click()
    expect(loc("#watch")).to_have_text("提醒已开启")
    loc("#watch").click()
    page.get_by_role("button", name="清除提醒").click()
    expect(loc("#watch")).to_have_text("画面提醒")
    page.wait_for_timeout(1300)
    expect(loc("#notice")).to_be_hidden()
    loc("#webcam").click()
    expect(loc("#preview")).to_be_hidden()
    loc("#voice").click()
    expect(loc("#voice")).to_have_attribute("aria-pressed", "true")
    loc("#voice").click()
    assert page.evaluate("tracks.length===2 && tracks.every(t => t.readyState==='ended')")
    loc("#end").click()
    page.set_viewport_size({"width": 390, "height": 844})
    loc("#translate").click()
    expect(loc("#compose")).to_be_hidden()
    loc("#voice").click()
    expect(loc("#voice")).to_have_attribute("aria-pressed", "true", timeout=30000)
    case = bench_live.CASES[3]
    clip = bench_live.path_for(case.voice, case.lines[0])
    if not clip.exists():
        bench_live.prepare((case,))
    audio = base64.b64encode(speech.wav(clip.read_bytes(), 16000)).decode("ascii")
    page.evaluate("raw => say(raw)", audio)
    expect(loc("#log")).to_contain_text("苹果", timeout=15000)
    expect(loc("#log")).to_contain_text(re.compile("apple", re.I), timeout=15000)
    loc("#end").click()
    loc("#talk").click()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert page.evaluate("tracks.every(t => t.readyState==='ended')")
    assert not errors, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimal", action="store_true")
    minimal = parser.parse_args().minimal
    with tempfile.TemporaryDirectory() as folder, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        launcher = Path(folder) / "open.html"
        options = {}
        if minimal:
            options = dict(
                engine=minimal_engine, voices=[dict(id="local-melo", name="小芽", language="zh/en")]
            )
        app = create_app(secrets.token_urlsafe(36), port=sock.getsockname()[1], launcher=launcher, **options)
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, proxy_headers=False, log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.05)
            assert server.started
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    headless=True,
                    channel=os.getenv("BROWSER_CHANNEL") or None,
                    args=[
                        "--use-fake-device-for-media-stream",
                        "--use-fake-ui-for-media-stream",
                        "--mute-audio",
                    ],
                )
                (exercise_minimal if minimal else exercise)(browser, launcher)
                browser.close()
        finally:
            server.should_exit = True
            thread.join(timeout=5)
    if minimal:
        print("OK · 缺少视频解码器和系统音色时自动降级，仍可连续发送文字并播放")
    else:
        print("OK · 本机登录、文字、播放回执、虚拟摄像头、画面提醒设置、麦克风开关、合成中文到英语口译")


if __name__ == "__main__":
    main()
