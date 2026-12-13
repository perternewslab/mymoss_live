# 小芽 Live · 独立本机语音服务

小芽可以直接和人对话，或者为现有程序提供实时 WebSocket 接口。[原家庭复习应用](LOCAL_LIVE.md)使用独立的部署和权限。小芽 Live 不读取家庭账号、学习记录或奖励。正常运行无需第三方 API 密钥。

[逐题对比](docs/live-retest/index.html) · [实测与失败样本](docs/live-retest/README.md) · [MOSS Live 1.1 能力拆解](docs/moss-live-research.md) · [本机试听](data/live-bench/retest/listen/index.html)

## 现在就用

1. 在这台 Windows 电脑双击 [Start-Live.cmd](Start-Live.cmd)。已经启动时会打开现有实例。首次启动请保留控制台，关闭服务可在该窗口按 Ctrl+C。服务运行中也可以直接打开 [open.html](data/live-gateway/open.html)。
2. 用 Edge 或 Chrome 选择「开始语音」并授权麦克风。可以先用文字试一句。页面打开时不采集声音或画面。请戴耳机以减少回声。
3. 试讲时把设置里的「接话节奏」改成「多等一会儿」。试说“请你当我的同学，听我讲勾股定理，每次只问一个问题”。再故意把条件讲错，中途订正，看看它能否接住。独立页是通用陪练。保存学习记录、四项评价和家长复核请走原家庭端。
4. 添加课本照片后问“左边这幅图说明了什么”。或开启摄像头、共享屏幕，在「画面提醒」中输入“桌上出现红色卡片”。它会在空闲时约每两秒检查新画面，符合时提醒一次。切到后台会关闭音视频采集。
5. 「中英口译」在一句话结束后给出译文。说一段中文，再换成英文试试。切换模式会重新建连。

浏览器入口文件含会轮换的一次性登录码，勿发给其他人。直接访问裸地址没有初始凭据。首次连接会加载模型，长时间闲置后再连也可能需要等待。没有 VP8 解码器时仍可发文字、语音和图片。视觉模型需另行安装才能看懂图片。系统音色按实际安装情况列出。

## 接入已有程序

网关只监听 `127.0.0.1:18770`，本机对话和视觉推理进程分别使用回环端口 `18778` 和 `18779`，不要将此开发服务端口暴露给局域网或公网。家长和孩子手机继续用家庭服务原来的 HTTPS 地址与配对授权。普通家庭电脑模式在家庭进程内运行，独立网关不会替换已运行的旧进程，也不会更改家长的服务选择。

| 项目 | 本机设置 |
| --- | --- |
| 普通对话 | `ws://127.0.0.1:18770/v1/realtime?model=moss-live-1.1` |
| 中英双向口译 | `ws://127.0.0.1:18770/v1/realtime/interpret?model=moss-live-1.1&source=zh&target=en&bidirectional=1` |
| 本机音色目录 | `GET http://127.0.0.1:18770/v1/audio/voices` |
| 服务端认证 | 用 `data/live-gateway/token.txt` 内容作请求头 `Authorization: Bearer …`。请勿复制到浏览器、URL 或日志。模型名用于兼容现有客户端，实际推理在本机完成。 |
| 浏览器认证 | 启动文件交换有效期 8 小时的本机 HttpOnly Cookie。每次 WebSocket 使用独立的 30 秒单次票据。 |
| 连接限制 | 每个进程至多 3 路同时会话，单次上限 1 小时。上限不能当成长时稳定性测试结果。 |

[实时语音测试程序](tools/retest_live.py)中的 `gateway` 演示了如何让原客户端连接本机服务，也可参照[双语和工具调用](tests/live_product_flow.py)及[视频分片](tests/live_vision_flow.py)直接接入。下列 Python 示例在[项目根目录](README.md)运行，读取本机服务密钥，发文字并真正收取合成语音，使用服务端播放时钟。不会把声音播到扬声器。

```python
import asyncio
import json
from pathlib import Path
from websockets.asyncio.client import connect

async def main():
    url = "ws://127.0.0.1:18770/v1/realtime?model=moss-live-1.1"
    key = Path("data/live-gateway/token.txt").read_text("ascii").strip()
    async with asyncio.timeout(60), connect(
        url, additional_headers={"Authorization": "Bearer " + key}, proxy=None, compression=None
    ) as ws:
        async def send(action, **kwargs):
            await ws.send(json.dumps(dict(action=action, **kwargs), ensure_ascii=False))

        await send("attach_session", memory_scope="session")
        size = 0
        async for packet in ws:
            if isinstance(packet, bytes):
                size += len(packet)
                continue
            event = json.loads(packet)
            action, data = event["action"], event.get("data", {})
            if action == "error" or data.get("error"):
                raise RuntimeError(data.get("error"))
            if action == "session_attached":
                await send("media.configure", playback="server")
            elif action == "media.configured":
                await send("conversation.item.create", item={
                    "type": "message", "role": "user", "content": "请用一句话介绍月亮。"
                })
            elif action == "conversation.item.created":
                await send("response.create", response={"instructions": "简短回答。"})
            elif action == "output.transcript.done":
                print(data["text"])
            elif action == "response.ended":
                assert data["status"] == "completed" and size > 0
                print("收到音频字节", size)
                await send("session.close", forget=True)
            elif action == "session.closed":
                break

asyncio.run(main())
```

### 实时发送与接收

- 握手后先发 `attach_session`，等待 `session_attached`。用 `session.update` 设置人设、指令、接话速度、待机、语言和工具。更新失败应检查返回的 `error`。发 `mic_state` 并置 `enabled=true` 后，按实时节奏发送 16 kHz、单声道、小端 PCM16。每 20 ms 一帧为 640 字节，停顿时持续发送静音。
- 默认接收 48 kHz PCM16，也可协商 16 或 24 kHz。默认客户端播放时钟，`response.audio.context` 后紧跟对应的二进制块。实际播放后回送 `playback.chunk.completed`，全部播完后回送 `playback.completed`。收到 `response.audio.stop` 就清空这轮剩余声音，回送 `playback.stopped`。参考[网页播放器](web/live-demo/playback.js)。
- 带视频时先发 `media.mode` 并设置 `binary_protocol=tagged-v1`，再协商 `media.configure`。麦克风为 `0x00`，摄像头和屏幕 VP8 为 `0x05`、`0x06`，屏幕 PCM16 为 `0x07`。视频时间戳按 16 kHz 样本计数。网页一次共享一路画面，默认不录制系统声音。接口单独传入的屏幕声音最多保留最近 6 秒作背景转写。
- `conversation.item.create` 可写入文字或至多 4 张 JPEG、PNG、GIF 静态图片。写入后用 `response.create` 触发回答或朗读指定 `speech`。支持排队、取消、单条历史读取和删除。`change_voice` 使用目录里的 `voice_name`，之后的发言生效。`visual.watch` 是本地扩展，传入 `condition` 字符串，传空串清除。
- 工具限 32 个函数，每个至多 16 个平面参数，可用字符串、整数、数字、布尔值和枚举。客户端收到 `response.function_call_arguments.done` 后负责权限判断、实际执行和幂等。用 `function_call_output` 回填，收到确认后以 `response.create` 的 `call_ids` 续答。若播放未结束，等待 `response.ended` 后重试。异步支持修订和取消，改参后旧结果作废。服务自身不执行外部操作。
- 默认 `memory_scope=session`，断线可凭相同身份、`user`、`session_id` 和创建选项恢复。显式选择 `memory_scope=user` 时需独立、非空的 `user`，同一身份和用户只允许一个写入会话。此模式禁用图像和视频。`user` 只是受信调用方划分的命名空间，调用方负责验证实际用户身份。
- 记忆只在进程内保存。最多 32 个会话、每个最多 64 条消息，断开 30 分钟过期，满载时可更早回收。普通对话模型只读取最近 6 轮，网页当轮最多 2,000 字，较长历史会截短。上传图片在当前连接中使用。清空用户记忆可在空闲时发送 `session.memory.clear`，或结束时 `session.close` 指定 `forget=true`。网页正常结束会请求遗忘。异常断开按过期规则处理。

## 实际覆盖和差距

| 能力 | 已实现和验证 | 仍需补足 |
| --- | --- | --- |
| 边听边说 | Silero、SenseVoice、Qwen3-4B、MeloTTS，流式字幕、插话、短附和过滤、停顿控制、可选 Windows 音色 | 主要靠语音活动和转写判断时机，不能可靠分辨旁人、自然附和和主讲人。未做多人和真机声学等效测试 |
| 口译 | 中英各一次实际语音到语音，网页双向模式 | 按句翻译。未实现长句未结束先输出的流式同传和全部目标语言 |
| 视觉 | 本地 Qwen3-VL-4B 读取图像和抽样帧。测过静图、蓝色不触发、红色视频分片触发一次 | 使用当前帧，连续动作、前后关系、复杂指代及 VP9/H.264 尚未覆盖 |
| 历史与多路 | 实测三路独立文字提问、语音回复和追问。测试同用户接续、不同用户隔离与删除 | 未做一小时连续负载、断网恢复压力测试或跨机器持久记忆 |
| 工具 | 实测图书库存请求、等待时响应心跳、客户端回传模拟库存 8 并实际播报。测试重复、修订、取消和迟到结果 | 未复现持续后台自主协作、完整委派、服务端文件沙箱、内置搜索 |
| 应用兼容 | 原家庭客户端连接、实时语音、回执、打断。家庭流程另测过讲题、四项评价、家长复核 | 部分控制事件、二进制编解码和异常事件尚不等价，不能直接替换所有 MOSS 客户端 |

## 新电脑安装和本机验证

已安装的电脑直接使用最上面的入口。新电脑需要 Windows x64、Python 3.12、兼容的 NVIDIA 显卡和驱动。请安装 uv，从项目根目录运行以下命令。安装会联网下载公开模型和运行时并校验文件，正常推理不联网。视觉部分可选，语音仍需安装对话模型。

```powershell
uv venv --python 3.12 .venv
$py = ".\.venv\Scripts\python.exe"
uv pip install --python $py -c constraints.txt -r requirements.txt -r requirements-audio.txt -r requirements-vision.txt
& $py -m tools.setup_audio
& $py -m tools.setup_brain install
& $py -m tools.setup_vision install
& $py -m server.live_gateway --open
```

本机网关运行时可在另一窗口验证。浏览器测试使用 Playwright、Edge、临时网关和虚拟设备，视觉测试使用合成图片。这些测试都不需要 MOSS 账户。原家庭端的 `tests.local_flow` 联调脚本见[迁移归档](archive/README.md)。

```powershell
$py = ".\.venv\Scripts\python.exe"
uv pip install --python $py -r requirements-dev.txt
$env:BROWSER_CHANNEL = "msedge"
& $py -m unittest discover
& $py -m tests.gateway_browser
& $py -m tests.gateway_browser --minimal
& $py -m tests.live_product_flow
& $py -m tests.live_parallel_flow
& $py -m tests.live_vision_flow --gpu
```

首次浏览器测试出现过一次已连接但无回复。随后的多次浏览器测试通过，未能稳定复现。遇到无法回答时请先检查本机模型进程与显存，再尝试新对话。不会自动改用云端。
