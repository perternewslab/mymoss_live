# 小芽 Live 2 · 使用与接口

小芽可以直接和人对话，也可以为现有程序提供与 MOSS Live 1.1 兼容的实时 WebSocket 接口。设计与取舍见[架构说明](docs/architecture.md)，和 MOSS Live 的同题对照见[实测结果](docs/duplex-results/README.md)。

## 现在就用

服务跑在 GPU 主机上，只监听回环地址。在开发机上通过 SSH 隧道访问：

```bash
deploy/gpu.sh start          # 启动四个进程：llm、asr、tts、gateway（已启动的会跳过）
deploy/gpu.sh tunnel         # 保持运行：把网关转发到本机 http://127.0.0.1:18770
deploy/gpu.sh open           # 另开一个终端，打印一次性的浏览器登录链接
```

1. 用 Chrome 或 Edge 打开打印出的链接，选择「开始语音」并授权麦克风。请戴耳机，外放时回声会被识别成插话候选（多数会被过滤，但会影响体验）。
2. 直接说话。助手说话时可以随时插话；只说“嗯”“对”不会打断它。页面右上角显示每一轮从你说完到服务器送出第一段声音的毫秒数，不含你到服务器的网络往返。
3. 设置里可以换音色、语速、回复语言（14 种）和接话节奏。「快速接话」等待 0.26 秒静音就回答，「多等一会儿」适合讲题或思考较多的场合。
4. 添加图片、开启摄像头或共享屏幕后可以直接问画面里的内容。在「画面提醒」里写一个条件，条件出现时它会主动提醒一次。
5. 「实时口译」可选 14 种语言里的任意两种互译，边说边译。

登录链接只能用一次，用后自动轮换；浏览器之后凭 HttpOnly Cookie 在 8 小时内换取每次连接的单次票据。不要把 18770 端口暴露到公网；要从别的设备直接访问，用下一节的 HTTPS 入口。

## 用手机直接打开

不开隧道、直接在手机上试，可以打开主机上的 HTTPS 入口：

```bash
deploy/gpu.sh phone        # 打开入口，打印带访问码的链接，并生成一张二维码图片 data/phone-link.png
deploy/gpu.sh phone off    # 关闭入口
```

用手机相机扫二维码，或者把链接发到手机上打开。之后：

1. **证书提示。** 浏览器只在 HTTPS 页面上开放麦克风，所以入口用 HTTPS。主机只有 IP 地址和映射出来的端口，申请不到公共证书，证书由服务自己签发，第一次打开时浏览器会提示“连接不是私密连接”。选“高级”再选“继续前往”。地址漏了 `https://` 也会被自动带到 HTTPS。
2. **安卓。** 用 Chrome 或 Edge。微信等应用的内置浏览器不让继续访问，请换成系统浏览器。
3. **iPhone 和 iPad。** Safari 要先信任签发者才允许建立语音连接。点“开始语音”后页面会给出步骤：下载证书，在“设置”里安装，再到“通用 → 关于本机 → 证书信任设置”里打开开关。这条路径没有在真机上验证过。
4. **开始说话。** 点“开始语音”并允许使用麦克风。摄像头按钮旁边可以切换前后镜头。通话期间屏幕保持常亮。

页面顶部的“网络 xx ms”是手机到服务器的往返时间，“响应 xx ms”是从你说完到听到声音的总时间，等于服务器耗时加上这段往返。外放时回声消除不如耳机稳定，戴耳机更接近真实水平。

这个入口只提供网页和对话，不提供运维接口，也不接受后台任务。链接里的访问码相当于密码，只保存在手机浏览器里；要换一个，删除主机上的 `data/live-gateway/public.key` 再执行一次 `deploy/gpu.sh phone`。证书是自己签发的，不能防止有人在网络中间冒充服务器，所以它适合测试，不适合长期对外提供服务。

## 接入已有程序

| 项目 | 设置 |
| --- | --- |
| 对话 | `ws://127.0.0.1:18770/v1/realtime?model=moss-live-1.1` |
| 同传 | `ws://127.0.0.1:18770/v1/realtime/interpret?model=moss-live-1.1&source=zh&target=en`，可加 `bidirectional=1`、`voice=<音色>` |
| 音色目录 | `GET /v1/audio/voices`；`POST /v1/audio/voices` 注册新音色 |
| 文件 | `POST /v1/files`（multipart，`purpose=user_data`）；`GET /v1/files/{id}/content` |
| 健康检查 | `GET /v1/health` |
| 服务端鉴权 | 请求头 `Authorization: Bearer <token>`，用 `deploy/gpu.sh token` 取得。不要放进浏览器、URL 或日志 |
| 连接限制 | 同时 3 路会话，单次 60 分钟 |

下面的例子发一句文字、收取合成语音，由服务端代为确认播放（`playback=server`）：

```python
import asyncio, json
from websockets.asyncio.client import connect

TOKEN = "..."  # deploy/gpu.sh token

async def main():
    url = "ws://127.0.0.1:18770/v1/realtime?model=moss-live-1.1"
    async with connect(url, additional_headers={"Authorization": "Bearer " + TOKEN}) as ws:
        send = lambda action, **f: ws.send(json.dumps({"action": action, **f}, ensure_ascii=False))
        await send("attach_session")
        size = 0
        async for packet in ws:
            if isinstance(packet, bytes):
                size += len(packet)            # 48 kHz 单声道 PCM16
                continue
            event = json.loads(packet)
            action, data = event["action"], event.get("data", {})
            if action == "session_attached":
                await send("media.configure", playback="server")
            elif action == "media.configured":
                await send("conversation.item.create",
                           item={"type": "message", "role": "user", "content": "请用一句话介绍月亮。"})
            elif action == "conversation.item.created":
                await send("response.create", response={"instructions": "回答用户刚才的话。"})
            elif action == "output.transcript.done":
                print(data["text"])
            elif action == "response.ended":
                print("收到音频字节", size)
                await send("session.close")
            elif action == "session.closed":
                break

asyncio.run(main())
```

实时语音的完整客户端（按 20 毫秒发麦克风帧、按播放进度回执、处理停止）可参照[测试客户端](tools/duplex/client.py)和[网页播放器](web/live-demo/playback.js)。

### 协议要点

事件名、字段和时序与 [MOSS Live 接口参考](https://platform.moss.cn/docs/reference/moss-live/)一致，现有 MOSS 客户端改地址和密钥即可连接。

- **建连**：首条消息 `attach_session`，可带 `session_id`（断线重连）、`memory_scope`（`session` 或 `user`）、`delegation`（`none`、`client`、`server`）。
- **配置**：`session.update`（人设、指令、工具、场景、待机、回复语言，整批校验，任一字段不合法则全部不生效）、`change_voice`、`client_context.update`（时区和经纬度，未上报时按北京时间）、`media.output.configure`（音量、语速、下发提前量）。
- **音频**：上行 16 kHz PCM16 或 Opus 包表，下行 PCM16（48、24、16 kHz）、Opus 或 MP3，由 `media.configure` 协商。麦克风开启后要按实时速度持续发送，静音也要发。
- **话轮事件**：`input.speech.started/stopped`、`input.transcript.updated/done/revised`、`input.completed`（`outcome` 为 `response` 或 `no_response`）、`response.created`、`response.audio.started/context/done/stop`、`output.transcript.updated/done`、`response.ended`、`response.interrupted`。
- **应用播报**：`response.create` 的 `speech`（原样朗读）、`instructions`（按指令组织回答）、`call_ids`（工具结果续答），最多排队 8 条，可用 `interrupt` 抢占、`response.cancel` 撤回。
- **历史**：`conversation.item.create/retrieve/delete`，支持文本和最多 4 张图片。
- **工具**：`session.update.tools` 注册，最多 128 个。同步工具在同一轮回复里等结果；`async_query`、`async_effect` 先口头确认、稍后单独播报结果，可用 `session.tool_task.revise/cancel` 改参或取消。服务自身不执行应用的工具。
- **后台任务**：`delegation=server` 时可用 `session.files.attach`、`session.delegation.submit/list/cancel`，进度通过 `session.delegation.updated` 下发；用户也可以直接用语音交办。`delegation=client` 时服务下发 `session.delegation.created`，应用用 `session.thinking/commentary/instructions.append` 回传；其中 `purpose=reasoning` 的委派表示当前回答正在等结论（最多 `timeout_ms`），`purpose=task` 的结果则稍后单独播报。
- **视频**：`media.mode` 启用 `tagged-v1` 后协商 VP9、VP8 或 H.264，摄像头 `0x05`、屏幕 `0x06`、屏幕声音 `0x07`。
- **待机**：`idle_timeout_s` 与 `wake_policy`，状态变化通过 `session.paused/resumed` 通知。

### 在 MOSS 协议之外增加的内容

| 扩展 | 说明 |
| --- | --- |
| `input.completed.data.decision` | 这一轮为什么接话或不接话：判断类别、等待的静音、韵律判停概率 |
| `session.closed.data.metrics` | 每次回复在服务器内部各阶段的耗时，便于排查延迟 |
| `visual.watch` | 用一句话设置画面条件，出现时提醒一次；指令里写的画面规则也会自动生效 |
| `POST /v1/audio/voices` | JSON `{id, name, language, sample_rate, audio}`（Base64 的单声道 PCM16，2 到 30 秒）注册克隆音色 |
| 持久的用户记忆 | `memory_scope=user` 的对话记录写入磁盘，服务重启后仍在；`session.memory.clear` 立即清除 |
| 长通话记忆 | 对话长到放不进模型上下文时，移出的部分会整理成一份长期记忆继续生效，并随用户记忆一起保存 |
| 内置联网搜索 | 模型需要实时信息时自行搜索，次数计入 `usage.web_search_count` |
| 离线模式 | `LIVE_FRONT=local` 时不调用任何云端接口，联网搜索默认关闭 |

## 配置

网关读取进程环境变量和项目根目录的 `.env.local`（不入库）：

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | 无 | 云端模型密钥。缺省时自动只用本地模型 |
| `LIVE_FRONT` | `hybrid` | `hybrid` 快慢分工；`local` 全本地，不创建任何云端端点；`cloud` 回答全部交给云端模型 |
| `LIVE_CLOUD_URL` / `LIVE_CLOUD_MODEL` / `LIVE_DEEP_MODEL` | DeepSeek、`deepseek-flash`、`deepseek-v4-pro` | 任何兼容 OpenAI 接口的服务都可以 |
| `LIVE_LOCAL_URL` / `LIVE_LOCAL_MODEL` | `http://127.0.0.1:18778/v1`、`front` | 本地 llama.cpp |
| `LIVE_SEARCH` | `1`（`LIVE_FRONT=local` 时为 `0`） | 内置联网搜索的开关 |
| `LIVE_DELEGATION` | `1` | 设为 `0` 关闭服务端后台任务 |
| `LIVE_HOSTS` | 无 | 额外允许的 `Host` 头（隧道使用其他本地端口时） |
| `LIVE_PUBLIC_PORT` | 无 | 设置后在这个端口上打开给手机用的 HTTPS 入口，由 `deploy/gpu.sh phone` 写入 |
| `LIVE_PUBLIC_URL` | 自动 | 从外面访问上面那个端口用的地址，例如 `https://203.0.113.5:30155`；主机环境里有端口映射信息时自动得出 |

## 数据去向

| 数据 | 默认（`LIVE_FRONT=hybrid`） | `LIVE_FRONT=local` |
| --- | --- | --- |
| 麦克风声音、合成出的声音 | 只在 GPU 主机上处理，不保存 | 同左 |
| 对话文字、人设和指令 | 寒暄由本机模型回答；其余话轮连同最近的对话记录发给云端模型（默认 DeepSeek） | 不出主机 |
| 摄像头和屏幕画面 | 提问时的最新画面随问题发给云端模型；按规则巡检的画面只在本机判断 | 不出主机 |
| 联网搜索 | 搜索词发给搜索引擎 | 默认关闭 |
| 对话记录与长期记忆 | 只在 `memory_scope=user` 时写入主机的 `data/live-gateway/memory.json`，`session.memory.clear` 立即删除 | 同左 |

## 在新的 GPU 主机上安装

完整的步骤、每一步应该看到什么、出错时怎么办，都写在[部署手册](deploy/README.md)里。它是给代为部署的智能体准备的，人照着做也一样。

需要一台 x86_64 Linux 主机、30 GB 以上显存的 NVIDIA 显卡、CUDA 工具包和 30 GB 磁盘。现在的配置在 32 GB 显存的 RTX 5090 上实测占用 24.7 GB，24 GB 的显卡放不下；换更小的本地模型可以省显存，但这种配置没有测过。在开发机上把 SSH 地址写进 `security_info.md` 或设置 `LIVE_GPU_HOST`、`LIVE_GPU_PORT`，然后：

```bash
deploy/gpu.sh doctor     # 主机够不够格，只读不写
deploy/gpu.sh sync       # 同步代码（不含数据和密钥）
deploy/gpu.sh secrets    # 写入云端模型密钥
deploy/gpu.sh setup      # 安装环境、编译 llama.cpp、下载模型（约 10 分钟，可重复执行）
deploy/gpu.sh start && deploy/gpu.sh wait      # 等到四个进程都就绪，输出 ready
deploy/gpu.sh run "/opt/live/venv/bin/python -m tools.smoke"   # 端到端自检，应以 ALL CHECKS PASSED 结束
```

[安装脚本](deploy/setup_gpu.sh)按验证过的版本安装：Python 包的版本在 [deploy](deploy) 目录的两个约束文件里，llama.cpp 的提交和各模型的版本写在脚本里。

## 验证

```bash
# 开发机，不需要 GPU 和网络
.venv/bin/ruff check server tools tests
.venv/bin/python -m unittest discover -s tests

# GPU 主机
deploy/gpu.sh run "/opt/live/venv/bin/python -m tools.smoke"              # 半分钟的端到端自检，部署或重启后先跑它
deploy/gpu.sh run "/opt/live/venv/bin/python -m tools.speech_check"       # 识别与合成自检
deploy/gpu.sh run "/opt/live/venv/bin/python -m tools.reflex_eval"        # 话轮判断提示词评测
deploy/gpu.sh run "/opt/live/venv/bin/python -m tools.knowledge_eval"     # 两个模型答知识题各错多少
deploy/gpu.sh run "/opt/live/venv/bin/python -m tools.duplex.run local --out data/duplex/runs/check"
deploy/gpu.sh run "/opt/live/venv/bin/python -m tools.duplex.soak local --minutes 30"   # 一次长通话

# 开发机，隧道开着时：用无头浏览器把网页走一遍（需另装 playwright）
.venv/bin/python -m tools.browser_check "$(deploy/gpu.sh open | tail -1)"
```

各项评测的做法、和 MOSS Live 的同题对照以及全部数字见[实测结果](docs/duplex-results/README.md)。

## 覆盖范围与差距

| 能力 | 已实现并实测 | 尚未做到 |
| --- | --- | --- |
| 全双工对话 | 语义判停、思考停顿等待、附和不打断、旁人说话不接话、回声过滤、抢话撤回、被误打断后续说 | 不区分声纹，多人轮流对助手说话时不知道谁是谁；前半句本身完整的话停顿 1 秒以上会被抢答，随后撤回 |
| 语音 | 14 种语言识别与合成，8 个内置音色，克隆注册，精确变速 | 没有做真人盲听评分；非中英语言只做了可懂度检查 |
| 同传 | 14 种语言任意互译，分句流式输出 | 分句之间的语气衔接偶有偏差；一条连接一位说话人 |
| 视觉 | 图片、摄像头、屏幕（VP9、VP8、H.264）、画面规则主动提醒 | 按单帧理解，不理解连续动作 |
| 工具与后台 | 同步、异步工具，改参与取消；服务端后台任务含搜索、抓取、Python、文件；客户端委派；难题先推理再回答 | Python 执行环境不是安全沙箱；没有内置的提醒和闹钟 |
| 协议 | 上述事件全部实现，含等待结论的 `purpose=reasoning` 委派；Opus、MP3、多采样率 | 与 MOSS 的逐事件比对只覆盖评测脚本用到的事件，错误码文案未逐条核对 |
| 运行 | 三路并发、断线重连、用户记忆持久化、30 分钟连续通话延迟和内存不漂移 | 更长的通话和更高的并发没有测 |
| 回答 | 有内容的回答由云端模型生成，盲评与 MOSS 相当 | 云端模型偶尔说错细节；云端接口变慢时回答跟着变慢 |
