# 迁移清单

本机于 2026 年 12 月 13 日从 `E:\AI\auto_poweroff` 中分离小芽 Live。当前开发入口在[上一级目录](../README.md)。旧项目中的家庭应用保留其本身需要的语音组件，今后两边可以独立升级。

## 2026 年 12 月的重构

小芽 Live 2 改为在 Linux GPU 主机上运行，语音识别、合成和对话引擎全部重写。原先只能在 Windows 上运行的实现保存在 [legacy](legacy) 目录，按原来的相对路径存放：

| 目录 | 内容 |
| --- | --- |
| [legacy/server](legacy/server) | 原对话引擎、SenseVoice 与 MeloTTS 封装、本机 llama.cpp 与视觉进程管理、Windows 音色、讲题提示词 |
| [legacy/tools](legacy/tools) | 原模型安装脚本、首测与复测的录制、评分和导出工具 |
| [legacy/tests](legacy/tests) | 原单元测试和 Windows 联调脚本 |
| [LOCAL_LIVE.md](LOCAL_LIVE.md) | 原家庭复习应用的使用流程与集成边界 |

这些文件不再被当前代码引用，其中的相对导入需要放回原位置才能运行。[首测](../docs/live-results/README.md)和[复测](../docs/live-retest/README.md)记录的是旧实现的成绩，保持原样。

## 代码与资料

[family-pilot.zip](family-pilot.zip) 是拆分前的源码快照，按原目录保留了 158 个文件。包括家庭端服务、Vue 客户端、对话协议实现、测试脚本、研究文档、原版报告、合成测试截图、依赖和启动脚本。需要追溯原来的 `tests.local_flow`、`tests.live_flow`、`tests.moss_flow`、`tests.test_live` 或 `LiveCall.vue` 时可以从中查阅。归档中的命令和端口对应历史部署，当前开发使用项目根目录。

[assets.json](assets.json) 记录 413 个静态文件的相对路径、字节数和 SHA-256。原模型、合成样本和音频均已存放在本项目。

| 文件夹 | 文件数 | 字节数 |
| --- | ---: | ---: |
| `data/local-audio` | 12 | 417,549,406 |
| `data/local-brain` | 38 | 4,805,216,132 |
| `data/local-vision` | 2 | 3,333,461,920 |
| `data/live-bench` | 359 | 154,392,822 |
| `data/live-gateway` 的预览图 | 2 | 530,402 |
| 合计 | 413 | 8,711,150,682 |

从开发根目录运行 `.\.venv\Scripts\python.exe -m tools.verify_assets` 可以离线校验所有静态资产、历史代码包和原交付记录引用的 13 份服务源码。运行 `.\.venv\Scripts\python.exe -m tools.export_retest --verify` 可复核测评的输入指纹、评分和报告。新实验请用新的结果目录，以便保留基准。

## 备份与访问

Git 保留当前代码、文档、评测 JSON 和文件清单。`data`、`ai_keys`、`.venv` 与历史源码压缩包只保留在本机。转移到其他机器时，另行保存历史归档、测评数据和模型。虚拟环境应重建，进程编号、临时授权和浏览器登录入口由程序生成。

原网关的本机 API 凭据继续可用。两个模型进程使用新生成的鉴权文件。可选的 MOSS 对照密钥只放在项目的私有配置目录中。家庭账本、手机证书、配对资料和其他模型的凭据未纳入本项目。
