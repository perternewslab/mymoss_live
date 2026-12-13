"""Offline phase sensitivity check using real Silero/SenseVoice and synthetic speech.

No WebSocket, cloud, microphone, model reply or audible output. The only
measurement is the decision to cancel an existing simulated playback.
"""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

from server import local_audio, local_live
from tools import bench_live as b

EXAMPLES = [
    ("Huihui", "嗯嗯。", False),
    ("Hanhan", "好的。", False),
    ("Zira", "Okay.", False),
    ("Huihui", "是九！", True),
    ("Huihui", "停！", True),
    ("Hanhan", "等一下。", True),
    ("Hanhan", "不对。", True),
    ("Zira", "Stop!", True),
]


async def check(clip, offset_ms):
    session = local_live.LocalConnection("", local_audio, None, local_audio.create_vad())
    playing = local_live._Turn("probe", bytearray())
    playing.sent = 1
    playing.draft = Mock()
    session.speaking = playing
    # Silence before and after speech does not use the speaker as an input.
    audio = bytes(32000 + 32 * offset_ms) + clip + bytes(16000)
    try:
        for start in range(0, len(audio), local_live.FRAME):
            await session.send(audio[start : start + local_live.FRAME])
            if session.speaking is None:
                return True
        return False
    finally:
        await session.close()


async def run():
    b.prepare(tuple(b.Case("probe", "", "", (text,), voice=voice) for voice, text, _ in EXAMPLES))
    rows = []
    for voice, text, expected in EXAMPLES:
        clip = b.path_for(voice, text).read_bytes()
        offsets = list(range(0, 32, 4))
        stops = [await check(clip, offset) for offset in offsets]
        rows.append(
            dict(
                voice=voice,
                text=text,
                sha256=hashlib.sha256(clip).hexdigest(),
                expected_stop=expected,
                offsets_ms=offsets,
                stopped=stops,
            )
        )
        print(voice, text, "expected stop" if expected else "expected continue", sum(stops), "stops / 8")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = asyncio.run(run())
    if args.out:
        args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), "utf-8")
