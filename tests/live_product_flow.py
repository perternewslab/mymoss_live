"""Opt-in functional tests on the local running gateway. No cloud or hardware microphone."""

import asyncio
import json
from contextlib import asynccontextmanager

from server import moss
from server.config import ROOT
from tools import bench_live


@asynccontextmanager
async def session(path="", query=""):
    key = (ROOT / "data/live-gateway/token.txt").read_text("ascii").strip()
    async with moss._DirectConnect(
        f"ws://127.0.0.1:18770/v1/realtime{path}?model=moss-live-1.1{query}",
        additional_headers={"Authorization": "Bearer " + key},
        proxy=None,
        compression=None,
        logger=moss._WIRE,
    ) as socket:

        async def send(action, **values):
            await socket.send(json.dumps(dict(action=action, **values), ensure_ascii=False))

        audio = bytearray()

        async def until(action):
            async with asyncio.timeout(35):
                while True:
                    raw = await socket.recv()
                    if isinstance(raw, bytes):
                        audio.extend(raw)
                        continue
                    frame = json.loads(raw)
                    assert frame["action"] != "error", frame["data"]["error"]["code"]
                    if frame["action"] == action:
                        return frame["data"]

        await send("attach_session", session_id=None, memory_scope="session", delegation={"type": "none"})
        await until("session_attached")
        await send("media.mode", binary_protocol="tagged-v1")
        await send("media.configure", playback="server")
        assert not (await until("media.configured")).get("error")
        yield send, until, socket, audio
        await send("session.close", forget=True)
        await until("session.closed")


async def tools():
    async with session() as (send, until, _, audio):
        tool = {
            "type": "function",
            "name": "lookup_book",
            "description": "按图书编号查询本地阅览室图书的库存数量",
            "execution_mode": "async_query",
            "read_only": True,
            "parameters": {
                "type": "object",
                "properties": {"number": {"type": "integer"}},
                "required": ["number"],
            },
        }
        await send(
            "session.update",
            session={"tools": [tool], "instructions": "用户要查书时调用 lookup_book，不猜库存。"},
        )
        assert not (await until("session.updated"))["error"]
        await send(
            "conversation.item.create",
            item={"type": "message", "role": "user", "content": "请查阅览室编号为 37 的图书还剩几本？"},
        )
        await until("conversation.item.created")
        await send("response.create", response={"instructions": "回应用户的请求。"})
        proposal = await until("response.function_call_arguments.done")
        assert json.loads(proposal["arguments"]) == {"number": 37}
        assert proposal["execution_mode"] == "async_query"
        await send("ping", timestamp=101)
        assert (await until("pong"))["client_timestamp"] == 101
        await until("response.ended")
        await send(
            "conversation.item.create",
            item={"type": "function_call_output", "call_id": proposal["call_id"], "output": {"copies": 8}},
        )
        await until("conversation.item.created")
        await send("response.create", response={"call_ids": [proposal["call_id"]]})
        reply = (await until("output.transcript.done"))["text"]
        await until("response.ended")
        assert any(token in reply for token in ("八", "8")) and audio, reply
        print("OK · 异步图书库存查询及结果播报", reply, flush=True)


async def interpret(lang, target, voice, text, key):
    case = bench_live.Case("translate", "", "", (text,), voice=voice)
    bench_live.prepare((case,))
    audio = bench_live.path_for(voice, text).read_bytes() + bytes(36000)
    async with session("/interpret", f"&source={lang}&target={target}") as (send, until, socket, out):
        await send("mic_state", enabled=True)
        clock = asyncio.get_running_loop().time
        start = clock()
        for i in range(0, len(audio), 640):
            await asyncio.sleep(max(0, start + i / 32000 - clock()))
            await socket.send(b"\x00" + audio[i : i + 640].ljust(640, b"\x00"))
        transcript = await until("input.transcript.done")
        answer = await until("output.transcript.done")
        assert transcript["text"] and answer["text"] and len(out) > 9600
        print("译文", transcript["text"], "→", answer["text"], len(out) // 96, "ms", flush=True)
        assert key in answer["text"].lower(), answer["text"]


async def main():
    await tools()
    await interpret("zh", "en", "Huihui", "桌子上有三个苹果。", "apple")
    await interpret("en", "zh", "Zira", "There is a blue book on the table.", "书")


if __name__ == "__main__":
    asyncio.run(main())
