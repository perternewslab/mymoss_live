"""Opt-in end-to-end check on an already running standalone gateway.

From the project root: python -m tests.live_vision_flow --gpu
This sends only generated pixels to the loopback endpoint. It never opens a
camera, a microphone, a display stream, a household database, or a cloud API.
"""

import argparse
import asyncio
import base64
import json
import logging

from websockets.asyncio.client import connect

from server.live_gateway import HOME, MODEL, PORT
from tests.test_live_media import _configure, _item, _packet, _state, _video
from tests.test_local_vision import _card, encode

URL = f"ws://127.0.0.1:{PORT}/v1/realtime?model={MODEL}"
_WIRE = logging.Logger("vision.synthetic.wire", level=logging.CRITICAL + 1)


class _LocalSocket(connect):
    def process_redirect(self, exc):
        return exc


async def _send(ws, action, **fields):
    await ws.send(json.dumps({"action": action, **fields}, ensure_ascii=False))


async def _receive(ws, expected=None):
    frame = await ws.recv()
    if isinstance(frame, bytes):
        raise AssertionError("Audio arrived without its context")
    event = json.loads(frame)
    action, data = event["action"], event.get("data", {})
    if action == "error" or action == "visual.watch.failed" or data.get("error"):
        raise AssertionError(f"Local gateway rejected the synthetic input ({action})")
    if expected and action != expected:
        raise AssertionError(f"Expected {expected}, received {action}")
    return data if expected else (action, data)


async def _reply(ws):
    """The gateway simulates a playback clock. Verify actual PCM and completed speech."""
    run = (await _receive(ws, "response.created"))["run_id"]
    text = ""
    audible = audio_done = False
    length = 0
    while True:
        action, data = await _receive(ws)
        if data.get("run_id") != run:
            raise AssertionError("Unexpected event during reply: " + action)
        if action == "output.transcript.done":
            text = data["text"]
        elif action == "response.audio.context":
            assert not audio_done
            pcm = await ws.recv()
            assert isinstance(pcm, bytes) and len(pcm) % 2 == 0
            assert abs(data["duration_ms"] - len(pcm) / 96) < 1
            length += len(pcm)
            audible |= any(abs(sample) > 300 for sample in memoryview(pcm).cast("h"))
        elif action == "response.audio.done":
            audio_done = True
        elif action == "response.ended":
            assert data["status"] == "completed" and text and audio_done and audible
            return text, round(length / 96)
        elif action not in ("output.transcript.updated", "response.audio.started"):
            raise AssertionError("Unexpected event during reply: " + action)


async def _silence(ws):
    # Wait longer than one watch poll, then use a ping as an ordering barrier.
    try:
        await asyncio.wait_for(ws.recv(), 2.8)
    except TimeoutError:
        await _send(ws, "ping", timestamp=20)
        assert (await _receive(ws, "pong"))["client_timestamp"] == 20
    else:
        raise AssertionError("Unexpected notification or speech")


async def exercise(ws):
    await _send(ws, "attach_session", memory_scope="session", delegation={"type": "none"})
    await _receive(ws, "session_attached")
    await _send(
        ws, "session.update", session={"reply_language": "zh", "instructions": "只用简短中文口语回答。"}
    )
    await _receive(ws, "session.updated")
    await _send(ws, "media.mode", binary_protocol="tagged-v1")
    await ws.send(json.dumps({**_configure(("vp8",), interval_ms=250), "playback": "server"}))
    config = await _receive(ws, "media.configured")
    assert config["video"]["stream"]["codec"] == "vp8" and config["playback"] == "server"

    uri = "data:image/png;base64," + base64.b64encode(encode(_card())).decode("ascii")
    message = _item(uri)
    message["item"]["content"].append({"type": "input_text", "text": "左边是什么颜色的什么形状？"})
    await ws.send(json.dumps(message))
    photo = (await _receive(ws, "conversation.item.created"))["item"]["id"]
    await _send(ws, "response.create", response={"instructions": "只用中文说出左边图形的颜色和形状。"})
    text, ms = await _reply(ws)
    print("合成双图形的左侧", text, ms, "ms", flush=True)
    assert "红" in text and "圆" in text
    await _send(ws, "conversation.item.delete", item_id=photo)
    await _receive(ws, "conversation.item.deleted")

    await ws.send(json.dumps(_state("camera")))
    rule = "画面是红色"
    await _send(ws, "visual.watch", condition=rule)
    assert (await _receive(ws, "visual.watch.updated"))["enabled"]
    blue, red = _video("blue")[0], _video("red")[0]
    await ws.send(_packet(5, 0, 1, blue))
    await _silence(ws)
    # Fragment a keyframe. The timestamp counts 16 kHz samples, not milliseconds.
    await ws.send(_packet(5, 44800, 3, red[:30]))
    await ws.send(_packet(5, 44800, 4, red[30:]))
    matched = await asyncio.wait_for(_receive(ws, "visual.watch.matched"), 10)
    assert matched["condition"] == rule
    text, ms = await _reply(ws)
    print("红色 VP8 触发的提醒", text, ms, "ms", flush=True)
    assert "提醒" in text
    await ws.send(_packet(5, 96000, 1, red))
    await _silence(ws)
    await ws.send(json.dumps(_state("camera", enabled=False)))
    await _send(ws, "session.close", forget=True)
    receipt = await _receive(ws, "session.closed")
    assert receipt["usage"]["video_duration_ms"] > 0
    print("OK · 真实本机视觉、中文语音、VP8 分片、蓝色未触发、红色只提醒一次")


async def run():
    token = (HOME / "token.txt").read_text("ascii").strip()
    async with (
        asyncio.timeout(75),
        _LocalSocket(
            URL,
            additional_headers={"Authorization": "Bearer " + token},
            proxy=None,
            compression=None,
            logger=_WIRE,
            close_timeout=2,
        ) as ws,
    ):
        await exercise(ws)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, action="store_true")
    parser.parse_args()
    asyncio.run(run())
