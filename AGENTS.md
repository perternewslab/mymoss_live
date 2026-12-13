# 小芽 Live 开发目录

本目录是小芽 Live 独立项目根目录。请在这里维护服务、网页、模型安装工具、实验和文档。开发命令见 [README.md](README.md)，接口与部署见 [LIVE_GATEWAY.md](LIVE_GATEWAY.md)，设计取舍见 [docs/architecture.md](docs/architecture.md)。

服务跑在远程 GPU 主机上，用 [deploy/gpu.sh](deploy/gpu.sh) 同步代码、启停进程和建立隧道；主机地址与密钥放在不入库的 `security_info.md` 和 `.env.local`。要在一台新主机上部署，按[部署手册](deploy/README.md)逐步执行，以 `tools.smoke` 输出 `ALL CHECKS PASSED` 为准。改动话轮判断或回答提示词后请重跑 `tools.reflex_eval` 和 `tools.knowledge_eval`，改动引擎后请重跑 `tools.duplex.run` 并用 `tools.duplex.report` 对照[当前基线](docs/duplex-results/README.md)。

拆分前的 Windows 本机实现和原家庭程序的联调边界见 [archive/README.md](archive/README.md)。已有的测评数据（`docs/live-results`、`docs/live-retest`）用来复核历史记录，新实验使用独立的输出目录。
