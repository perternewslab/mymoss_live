# 小芽 Live 2

自托管的全双工语音与视觉对话服务，对外兼容 MOSS Live 1.1 的实时接口。语音识别、语音合成、话轮判断和寒暄应答跑在自己的一块 GPU 上，需要讲出内容、联网搜索或调用工具的回答由云端大模型生成；也可以完全离线运行。

**[使用与接口](LIVE_GATEWAY.md)**　·　[架构与取舍](docs/architecture.md)　·　[与 MOSS Live 的对照实测](docs/duplex-results/README.md)　·　[MOSS Live 能力拆解](docs/moss-live-research.md)

## 它能做什么

- **边听边说**：寒暄约半秒开口，要讲内容的回答约 0.8 到 1 秒；思考中的停顿会等；“嗯”“对”不会打断它；对旁人说的话、导航播报不接话；真正的插话约 0.4 秒内停下，并只把用户实际听到的部分记入历史。
- **两个模型分工**：场面话由本地 9B 模型即时应答，凡是要讲出内容或办事的话轮都交给 DeepSeek。这样分是量出来的：本地模型答日常知识题约一成会说错，所以它不讲知识，也没有工具权限。云端卡住两秒以上时，助手先说一句“我想想啊”。
- **14 种语言**的识别、回复与同声传译；8 个内置音色，可上传录音克隆；语速 0.5 到 1.5 倍。
- **看得见**：图片、摄像头、共享屏幕；可以按指令里的画面规则主动提醒。
- **能办事**：联网搜索、同步与异步工具、后台任务（调研、表格分析、生成文件）在对话继续的同时执行，完成后择机播报；难题可以先想几秒再答。
- **记得住**：长通话里较早的内容会整理成长期记忆继续生效；`memory_scope=user` 时对话和记忆跨通话保留。
- **可离线**：`LIVE_FRONT=local` 时不创建任何云端连接。

## 快速开始

服务运行在 GPU 主机上（示例为一块 RTX 5090），开发机通过 SSH 隧道访问。主机地址和密钥写在不入库的 `security_info.md`。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -c constraints.txt -r requirements.txt -r requirements-dev.txt

deploy/gpu.sh doctor                                                 # 主机够不够格，只读不写
deploy/gpu.sh sync && deploy/gpu.sh secrets && deploy/gpu.sh setup   # 首次：约 10 分钟
deploy/gpu.sh start && deploy/gpu.sh wait                            # 等到四个进程都就绪
deploy/gpu.sh run "/opt/live/venv/bin/python -m tools.smoke"         # 端到端自检，应以 ALL CHECKS PASSED 结束
deploy/gpu.sh tunnel        # 保持运行
deploy/gpu.sh open          # 打印一次性的浏览器登录链接
```

在一台新主机上从头部署，照[部署手册](deploy/README.md)做：它写明了每一步应该看到什么、出错时怎么办，可以直接交给智能体执行。

用 Chrome 或 Edge 打开链接即可对话。想直接在手机上试，执行 `deploy/gpu.sh phone`，它会打开一个带访问码的 HTTPS 入口并给出链接和二维码（见[用手机直接打开](LIVE_GATEWAY.md#用手机直接打开)）。程序接入、配置项和协议说明见[使用与接口](LIVE_GATEWAY.md)。

## 目录

| 目录 | 用途 |
| --- | --- |
| [server](server) | 网关、给手机用的 HTTPS 入口、会话与记忆、音频编解码、媒体、工具状态机、MOSS 对照客户端 |
| [server/engine](server/engine) | 对话引擎：话轮判断、回复生成与播放、模型路由、同传、后台任务、提示词 |
| [server/speech](server/speech) | GPU 上的识别进程与合成进程、VAD、变速、进程间客户端 |
| [server/voices](server/voices) | 内置音色的参考录音与目录 |
| [web/live-demo](web/live-demo) | 网页客户端：音视频采集、播放回执、同传，无需构建 |
| [deploy](deploy) | [部署手册](deploy/README.md)，GPU 主机的检查、安装、启停、隧道脚本 |
| [tools](tools) | [部署后的端到端自检](tools/smoke.py)、[对照评测与长通话测试](tools/duplex)、[话轮判断评测](tools/reflex_eval.py)、[知识问答可靠性实验](tools/knowledge_eval.py)、[语音自检](tools/speech_check.py)、[声音质量测量](tools/voice_quality.py)、[网页检查](tools/browser_check.py)、[音色设计](tools/design_voices.py) |
| [tests](tests) | 不需要 GPU 和网络的单元测试与协议测试 |
| [docs](docs) | 架构、实测结果、MOSS 研究，以及拆分前的[首测](docs/live-results/README.md)和[复测](docs/live-retest/README.md)记录 |
| [archive](archive/README.md) | 拆分前的 Windows 本机实现与原家庭应用说明 |
| `data` | 运行状态、密钥、测试语音和评测原始记录，不入库 |

## 检查

```bash
.venv/bin/ruff check server tools tests
.venv/bin/python -m unittest discover -s tests
```

这两项不需要 GPU，也不联网。需要 GPU 主机的自检和评测命令见[验证](LIVE_GATEWAY.md#验证)。对照评测只有显式加 `--allow-cloud` 时才会把固定的合成测试语音发给 MOSS。
