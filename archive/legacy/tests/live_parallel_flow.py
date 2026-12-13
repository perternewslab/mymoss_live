"""Three synthetic, concurrent conversations on an already running local gateway."""

import asyncio
import time

from tests.live_product_flow import session

WORDS = ("桃子", "香蕉", "葡萄")


async def conversation(word, barrier):
    async with session() as (send, until, _, audio):
        async def turn(text):
            start = time.monotonic()
            size = len(audio)
            await send("conversation.item.create", item={"type": "message", "role": "user", "content": text})
            await until("conversation.item.created")
            await send("response.create", response={"instructions": "按要求回答，只说一个水果名。"})
            transcript = (await until("output.transcript.done"))["text"]
            result = await until("response.ended")
            assert result.get("status") == "completed" and len(audio) > size
            print(word, transcript, round(time.monotonic() - start, 2), "s", flush=True)
            assert word in transcript and not any(x in transcript for x in WORDS if x != word)

        await barrier.wait()
        await turn("这局游戏我选的水果是" + word + "。只重复我选的水果名。")
        await barrier.wait()
        await turn("刚才我选的是什么水果？")


async def run():
    barrier = asyncio.Barrier(len(WORDS))
    async with asyncio.timeout(60), asyncio.TaskGroup() as group:
        for word in WORDS:
            group.create_task(conversation(word, barrier))


if __name__ == "__main__":
    asyncio.run(run())
