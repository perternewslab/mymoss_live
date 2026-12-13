# 小芽 Live

本机运行的实时语音和视觉对话服务，兼容 MOSS Live 1.1 的部分接口。2026 年 12 月 13 日从家庭复习应用拆分。今后的代码、模型、实验和文档均在本项目根目录维护。

**[启动小芽](Start-Live.cmd)**　·　[运行中直接打开](data/live-gateway/open.html)　·　[使用与 API](LIVE_GATEWAY.md)　·　[逐题对比](docs/live-retest/index.html)　·　[八组盲听](data/live-bench/retest/listen/index.html)

## 本机开发

当前电脑已在 `E:\AI\mymoss_live` 准备独立的 Python 3.12 虚拟环境、模型、推理程序和测试数据。在该目录打开 PowerShell，执行下列命令。已有服务时会复用当前入口。

```powershell
Set-Location E:\AI\mymoss_live
.\.venv\Scripts\python.exe -m server --open
```

端口仅绑定本机。网关使用 `18770`，对话推理使用 `18778`，视觉推理使用 `18779`。双击 [Start-Live.cmd](Start-Live.cmd) 也可以打开网页。此服务不读家庭数据库，不需要家庭服务启动。浏览器入口含一次性登录凭据，请勿分享。新电脑的准备步骤见[安装说明](LIVE_GATEWAY.md#新电脑安装和本机验证)。

| 目录 | 用途 |
| --- | --- |
| [server](server) | WebSocket、语音与多模态推理、会话、工具、MOSS 对照客户端 |
| [web/live-demo](web/live-demo) | 独立网页、音视频采集、播放回执和中英口译，无需 Node 构建 |
| [tools](tools) | 模型安装、录音重放、评分、听感与交互报告导出 |
| [tests](tests) | 单元测试、Edge 浏览器、真实本地模型联调 |
| [docs](docs) | [MOSS 研究](docs/moss-live-research.md)、[初测](docs/live-results/README.md)、[复测](docs/live-retest/README.md)与原始证据 |
| [archive](archive/README.md) | 拆分前的源代码和家庭集成测试归档、逐文件校验清单 |
| `data` | 本机模型、运行状态和合成测试原始文件，单独备份 |
| `ai_keys` | 可选的 MOSS 对照密钥，仅在主动进行在线测试时使用 |

## 本地检查

```powershell
$py = ".\.venv\Scripts\python.exe"
.\.venv\Scripts\ruff.exe check server tools tests
& $py -m unittest discover
& $py -m tools.export_retest --verify
& $py -m tools.verify_assets
```

最后两项核对这台电脑保留的历史材料。整套文件校验会读取约 8.71 GB。这些命令不会发起计费请求。对照测试只在显式使用 `--allow-cloud` 时联网，优先读 `MOSS_API_KEY`，也可用 `ai_keys/moss_api.txt`。

更多联调步骤见[本机网关说明](LIVE_GATEWAY.md)。本地测评使用合成语音，仍有打断和停顿误判，不能据此宣称全面替代 MOSS。与原家庭系统的关系见[集成说明](LOCAL_LIVE.md)。
