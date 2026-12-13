# 部署手册：把小芽 Live 装到一台远程 GPU 主机上

按这份手册做完，一台带 NVIDIA 显卡的 Linux 主机上会跑起小芽 Live 的四个进程，并且有一条命令能证明它是好的。所有命令都在开发机上、项目根目录下执行；主机上的事由 [gpu.sh](gpu.sh) 通过 SSH 代办。系统是什么、为什么这样设计见[架构说明](../docs/architecture.md)，装好以后怎么用见[使用与接口](../LIVE_GATEWAY.md)。

## 做到什么算完成

1. `deploy/gpu.sh wait` 输出 `ready`。
2. `deploy/gpu.sh run "/opt/live/venv/bin/python -m tools.smoke"` 的最后一行是 `ALL CHECKS PASSED`。
3. 把入口交给了用户：隧道加登录链接；用户要求时再加手机入口。

第 2 条没有跑过，就不要说部署成功。

## 开始之前

| 需要 | 要求 | 没有时怎么办 |
| --- | --- | --- |
| SSH | 用密钥免密登录主机，过程中不能有任何提问。除 SSH 外，主机不需要对外开放任何端口 | 向用户要主机地址和登录权限 |
| 显卡 | NVIDIA，显存 30 GB 以上。标准配置实测占 24.7 GB：本地模型 10.7、语音合成 8.7、语音识别 5.3 | 24 GB 及以下的卡放不下，停下来问用户，见[显存不够](#显存不够) |
| 主机 | x86_64 Linux，NVIDIA 驱动和 CUDA 工具包（要有 `nvcc`），30 GB 可用磁盘，能访问 huggingface.co、github.com、pypi.org 和 download.pytorch.org | 第 2 步的 `doctor` 会逐项报告并给出补救办法 |
| 云端模型密钥 | DeepSeek 的 API Key。有内容的回答由它生成 | 可以不配，那样全部由本地模型回答，日常知识题约一成会说错。要把这一点告诉用户 |
| 开发机 | bash、ssh、tar | 都是系统自带的 |

## 规矩

- **密钥只进不出。** `security_info.md` 和 `.env.local` 不入库。不要把密钥打印出来，也不要写进文档、日志或提交说明。`deploy/gpu.sh token`、`open`、`phone` 的输出本身就是凭据，只交给用户。
- **不替用户做对外的决定。** 网关只监听回环地址：它是不加密的 HTTP，还带着运维接口，不要把 18770 端口暴露出去。给手机用的公网入口只在用户明确要求时打开。
- **不花用户没同意的钱。** `tools.duplex.run moss` 会调用按量计费的 MOSS 服务，部署不需要它。
- **动手删除之前先问。** 删除主机上的安装目录或 `data` 之前先向用户确认。主机上已经有别的程序在用显卡时也先问。
- **不提交、不推送**，除非用户要求。
- **出错时看日志找原因。** 不要跳过验证，也不要靠反复重装碰运气。

## 步骤

### 1. 指向主机

二选一。环境变量：

```bash
export LIVE_GPU_HOST=root@203.0.113.5 LIVE_GPU_PORT=22
```

或者在项目根目录写一个不入库的 `security_info.md`，`gpu.sh` 会读其中以 `ssh ` 开头的那一行，以及 `Deepseek Key` 下一行的密钥：

```text
ssh -p 22 root@203.0.113.5

Deepseek Key
<密钥>
```

然后确认能免密登录。第一次连接时顺便记下主机指纹：

```bash
ssh -p 22 -o BatchMode=yes -o StrictHostKeyChecking=accept-new root@203.0.113.5 true && echo ok
```

`gpu.sh` 只用地址和端口调用 `ssh`。要用特定的私钥或经过跳板机，把它们写进开发机的 `~/.ssh/config`。

安装位置默认是主机上的 `/opt/live`。要换地方（例如登录用户不是 root），先 `export LIVE_BASE=/home/<用户>/live`，在之后的每一条命令里保持这个变量，并把本手册命令里出现的 `/opt/live` 换成它。进程名和端口是固定的，所以一台主机同时只能运行一套安装。

### 2. 看主机够不够格

```bash
deploy/gpu.sh doctor
```

它只读不写，在第一次同步代码之前就能用。逐项列出系统、显卡、磁盘、工具、网络、安装状态和服务状态，最后给出结论。新主机上期望看到：

```text
== verdict
  Ready to install: deploy/gpu.sh sync, secrets, setup.
```

标着 `BLOCKED` 的项必须先解决，命令的退出码此时为 1：

| `BLOCKED` 的内容 | 处理 |
| --- | --- |
| 缺 git、cmake、ninja、g++、tmux、curl、openssl | 在主机上执行 `apt-get update && apt-get install -y git cmake ninja-build build-essential tmux curl openssl`（非 root 时加 `sudo`） |
| 缺 uv | 在主机上执行 `curl -LsSf https://astral.sh/uv/install.sh \| sh`，再 `ln -s ~/.local/bin/uv /usr/local/bin/uv`，让非交互的 SSH 也找得到它 |
| 缺 nvcc | 需要与驱动匹配的 CUDA 工具包，用来编译 llama.cpp。最省事的是换一个自带 CUDA 开发工具的镜像；自己安装时要保证 `nvcc` 在非交互 SSH 的 `PATH` 里 |
| 没有 nvidia-smi | 主机没有 NVIDIA 驱动，不能用 |
| 显存不到 30 GB | 见[显存不够](#显存不够)，先问用户 |
| 磁盘不到 30 GB | 换更大的盘，或者把 `LIVE_BASE` 指到够大的分区 |

网络一栏只做提示。huggingface.co 不通时，在第 5 步用镜像（`HF_ENDPOINT`）。

在主机上执行命令有两种写法。同步过代码之后用 `deploy/gpu.sh run "<命令>"`，它会先进入主机上的项目目录；同步之前直接用 `ssh`。

### 3. 同步代码

```bash
deploy/gpu.sh sync
```

期望输出 `synced to /opt/live/app`。它只复制代码，不复制 `data`、`.venv`、`security_info.md` 和 `.env.local`。本地删掉的文件不会在主机上跟着删除。

### 4. 写入云端模型密钥

```bash
deploy/gpu.sh secrets
```

密钥取自环境变量 `DEEPSEEK_API_KEY`，没有设置时取自 `security_info.md`。期望输出 `wrote the hosted-model key to /opt/live/app/.env.local`。密钥经标准输入传到主机，只替换自己那一行，文件里的其他设置保留。

不要把密钥直接写在命令行里，那样它会留在命令历史和你的对话记录里。用户把密钥发给你时，请用户自己把它放进 `security_info.md` 或环境变量。没有密钥就跳过这一步。

### 5. 安装

```bash
deploy/gpu.sh setup
```

它在主机上依次做五件事，全部按验证过的版本安装：

1. 检查工具是否齐全；
2. 建主环境（识别和网关），PyTorch 的版本会按主机的显卡驱动自动选择；
3. 建合成环境，它与主环境共用 PyTorch；
4. 取 llama.cpp 的指定提交并带 CUDA 编译；
5. 下载模型，共约 18 GB。

成功时最后一行是 `SETUP FINISHED`。在参考主机上全程约 10 分钟：编译 llama.cpp 约 3 分钟（12 核），其余是下载约 20 GB 的模型和软件包，网络慢的主机会长得多。装完占约 25 GB 磁盘。

需要知道的三件事：

- **可以重复执行。** 已完成的步骤会跳过。中途失败时，按最后几行的提示解决问题，再执行同一条命令。
- **断线和超时都不会中断安装。** 安装在主机上后台运行，这条命令只是跟着看日志。你的工具有执行时限时，把这条命令放到后台，或者干脆让它超时：安装照样继续。再执行一次 `deploy/gpu.sh setup` 会把日志从头重放一遍，然后等到安装结束。只想看一眼进度，用 `deploy/gpu.sh logs setup 20`。
- **huggingface.co 不通时**用镜像：`HF_ENDPOINT=https://hf-mirror.com deploy/gpu.sh setup`。这条路径没有验证过。

### 6. 启动并等它就绪

```bash
deploy/gpu.sh start
deploy/gpu.sh wait
```

`start` 立即返回，四个进程各自在一个 tmux 会话里加载模型。`wait` 一直等到四个进程都能应答才输出 `ready`，不要用固定时长的 sleep 代替它。模型文件在系统缓存里时约 20 秒；开机后第一次启动要从磁盘读 17 GB，会慢一些。默认最多等 240 秒，磁盘慢的主机用 `deploy/gpu.sh wait 600`。

超时的时候它会打印每个进程日志的最后两行，照着[出了问题怎么办](#出了问题怎么办)处理。

### 7. 验证

```bash
deploy/gpu.sh run "/opt/live/venv/bin/python -m tools.smoke"
```

约半分钟。它先用系统自己的音色合成几句“用户的话”，再像浏览器一样通过真实协议对网关说出来，逐段检查。全部通过时的输出：

```text
  pass  speech synthesis answers  (9.9 s of test speech)
  pass  the gateway accepts a session  (model routing: hybrid)
  pass  the greeting is recognized  (你好，今天过得怎么样？)
  pass  the greeting is answered aloud  (397 ms to first sound: 挺不错的，谢谢关心。你呢？)
  pass  small talk is answered by the local model  (judged Q)
  pass  the question is recognized  (请问，一年有几个季节？)
  pass  the question is answered correctly  (695 ms to first sound: 一年有四个季节，春夏秋冬。)
  pass  questions go to the hosted model  (judged T)
  pass  speaking over the answer stops it  (silent 281 ms after the user began)
  pass  answers start within a few seconds  (397 ms and 695 ms)
  pass  the session closes cleanly  ({"audio_duration_ms": 20710, "video_duration_ms": 0, "web_search_count": 0})
ALL CHECKS PASSED
```

判断结果只看每行开头的 `pass` 或 `FAIL`、最后一行和退出码（全部通过为 0）。括号里的内容每次都不一样：回答是模型当场说的，测试语音是当场合成的。毫秒数只用来发现明显的异常（回答超过 4 秒才开始算失败），不能当成性能指标，性能数字见[实测结果](../docs/duplex-results/README.md)。没有配云端密钥时，带 `local model` 和 `hosted model` 的两行不会出现，其余照常。

哪一行 `FAIL` 说明哪里有问题：

| 失败的检查 | 先看哪里 |
| --- | --- |
| speech synthesis answers | 合成进程：`deploy/gpu.sh logs tts` |
| the gateway accepts a session | 网关：`deploy/gpu.sh logs gateway`，以及 `deploy/gpu.sh wait` 是否通过 |
| ... is recognized | 识别进程：`deploy/gpu.sh logs asr` |
| ... is answered aloud、answers start within a few seconds | 本地模型：`deploy/gpu.sh logs llm`；显存是否被别的程序占用 |
| the question is answered correctly、questions go to the hosted model | 云端密钥是否有效、主机能否访问云端接口。网关日志里有 `model failed` 时会带上原因 |
| speaking over the answer stops it | 再跑一次；仍然失败时跑下面的 `tools.reflex_eval` |

想查得更细，还有两项，都不是必需的：

```bash
deploy/gpu.sh run "/opt/live/venv/bin/python -m tools.speech_check"   # 约 1 分钟，最后一行应为 speech check passed
deploy/gpu.sh run "/opt/live/venv/bin/python -m tools.reflex_eval"    # 约 15 秒，每一组判断都应是 100%
```

`speech_check` 用 8 个音色各说几句话再识别回来。参考主机上首包中位数约 80 毫秒，生成一秒音频约用 0.3 秒，462 个字零错误。它还会让三路同时合成：参考主机上每一路生成一秒音频要用 0.74 到 0.96 秒，都赶得上播放，但余量不大。显卡更慢的主机上这一项可能跟不上，那意味着三个人同时通话时声音会卡顿。

### 8. 把入口交给用户

**电脑浏览器，经 SSH 隧道。** 这是默认的方式，不对外开放任何端口：

```bash
deploy/gpu.sh tunnel     # 不会自己结束，放到后台运行：把网关转发到这台机器的 http://127.0.0.1:18770
deploy/gpu.sh open       # 打印一次性的登录链接
```

登录链接只能用一次。你自己用它测过之后，再执行一次 `open` 给用户一条新的。

隧道和浏览器必须在同一台机器上。用户的浏览器不在开发机上时，让用户在自己的电脑上执行 `ssh -N -L 18770:127.0.0.1:18770 -p <端口> <用户>@<主机>`，再打开你用 `open` 取到的链接。

**程序接入。** `deploy/gpu.sh token` 给出服务端凭据，接口见[使用与接口](../LIVE_GATEWAY.md#接入已有程序)。

**手机直接打开。** 只在用户要求时做，因为它会在公网上开一个端口：

```bash
deploy/gpu.sh phone       # 打开入口，打印带访问码的链接
deploy/gpu.sh phone off   # 关闭
```

开发机上装了开发依赖（`requirements-dev.txt`）时，它还会生成一张二维码图片 `data/phone-link.png`，方便用手机相机扫。这条命令会重启网关，正在进行的通话会断开。

主机上要有一个能从外面访问到的端口。默认监听 10100，用 `LIVE_PUBLIC_PORT=<端口> deploy/gpu.sh phone` 换一个。外面访问它用的地址会从主机的端口映射信息里自动得出；得不出来时命令会报错，这时用 `LIVE_PUBLIC_URL=https://<公网地址>:<公网端口>` 指明。证书是服务自己签发的，浏览器会警告一次，iPhone 还要多做一步信任，细节见[用手机直接打开](../LIVE_GATEWAY.md#用手机直接打开)。把这些连同链接一起告诉用户。

### 9. 向用户报告

说清楚这几件事：装在了哪台主机的哪个目录；`tools.smoke` 的结果；用哪条命令或哪个链接进入；有没有偏离标准配置（没配云端密钥、换了安装目录、用了镜像）；开没开公网入口，以及怎么关。

## 装好之后主机上有什么

```text
/opt/live
├── app/                 代码（deploy/gpu.sh sync 的目的地）
│   ├── .env.local       设置和密钥，权限 600
│   └── data/            运行中产生的一切，同步代码时不会被覆盖
│       ├── run/           进程之间互相认证用的随机密钥
│       ├── live-gateway/  服务端凭据 token.txt、一次性登录页 open.html、用户记忆 memory.json、
│       │                  手机入口的访问码 public.key 和证书 tls/
│       ├── voices/        注册的克隆音色（用到才出现）
│       ├── files/         上传的文件和后台任务的产物（用到才出现）
│       └── tasks/         后台任务的工作目录（用到才出现）
├── venv/                主环境，6.1 GB
├── venv-tts/            合成环境，0.5 GB
├── llama.cpp/           源码和编译结果，0.5 GB
├── models/              模型，17 GB
└── logs/                llm.log、asr.log、tts.log、gateway.log、setup.log
```

| 进程 | tmux 会话 | 端口（都只在回环地址上） | 日志里表示就绪的一行 |
| --- | --- | --- | --- |
| 本地语言模型 | `live-llm` | 18778 | `listening on http://127.0.0.1:18778` |
| 语音识别 | `live-asr` | 18781 | `asr listening on 127.0.0.1:18781` |
| 语音合成 | `live-tts` | 18782 | `tts listening on 127.0.0.1:18782` |
| 网关 | `live-gateway` | 18770；开了手机入口时还有 18771 | `Live gateway http://127.0.0.1:18770/` |

手机入口打开时，另有一个对外的端口（默认 10100）监听在所有地址上。

## 设置

写在主机的 `/opt/live/app/.env.local` 里，一行一个 `名字=值`，改完重启网关。完整的表在[使用与接口](../LIVE_GATEWAY.md#配置)，部署时常用的是：

| 名字 | 作用 |
| --- | --- |
| `DEEPSEEK_API_KEY` | 云端模型密钥，由 `deploy/gpu.sh secrets` 写入 |
| `LIVE_FRONT` | `hybrid`（默认）寒暄走本地、有内容的回答走云端；`local` 完全离线；`cloud` 回答全部走云端 |
| `LIVE_CLOUD_URL`、`LIVE_CLOUD_MODEL`、`LIVE_DEEP_MODEL` | 换成别的兼容 OpenAI 接口的服务。只验证过 DeepSeek |
| `LIVE_PUBLIC_PORT`、`LIVE_PUBLIC_URL` | 手机入口，由 `deploy/gpu.sh phone` 写入 |

只在开发机上起作用的环境变量：`LIVE_GPU_HOST`、`LIVE_GPU_PORT`（主机）、`LIVE_BASE`（安装目录）、`HF_ENDPOINT`（模型镜像）。

改一项设置的写法（先删掉旧的那一行，再写入新的）：

```bash
deploy/gpu.sh run "touch .env.local && sed -i '/^LIVE_FRONT=/d' .env.local && echo LIVE_FRONT=local >> .env.local"
deploy/gpu.sh restart gateway && deploy/gpu.sh wait
```

查看已有的设置用 `deploy/gpu.sh doctor`，它只列名字，不显示值。不要用 `cat` 把这个文件打印出来，里面有密钥。

## 日常操作

| 要做的事 | 命令 |
| --- | --- |
| 看状态 | `deploy/gpu.sh status`，或者更详细的 `deploy/gpu.sh doctor` |
| 看日志 | `deploy/gpu.sh logs gateway`（或 `llm`、`asr`、`tts`、`setup`）打印最后 60 行；后面跟一个数字改行数，跟 `-f` 持续跟随 |
| 停止、启动 | `deploy/gpu.sh stop`、`deploy/gpu.sh start`，可以跟一个进程名 |
| 更新代码 | `deploy/gpu.sh sync`，然后按下表重启，再 `deploy/gpu.sh wait` |
| 主机重启之后 | 进程不会自己起来：`deploy/gpu.sh start && deploy/gpu.sh wait` |
| 卸载 | 先问用户。`deploy/gpu.sh stop`，然后删除主机上的 `/opt/live` |

更新代码后要重启谁：

| 改了什么 | 重启 |
| --- | --- |
| `web/` 下的页面 | 不用重启，刷新页面 |
| `server/speech/asr_worker.py` | `deploy/gpu.sh restart asr` |
| `server/speech/tts_worker.py`、`server/speech/stretch.py`、`server/voices/` | `deploy/gpu.sh restart tts` |
| `server/config.py` | `deploy/gpu.sh restart`，全部重启（三个 Python 进程都读它） |
| `server/` 下的其他文件，以及主机上的 `.env.local` | `deploy/gpu.sh restart gateway` |
| `deploy/services.sh` 里 llama.cpp 的启动参数 | `deploy/gpu.sh restart llm` |

重启网关会断开正在进行的通话。改了提示词还要重跑 `tools.reflex_eval` 和 `tools.knowledge_eval`，改了对话引擎要重跑对照评测，见 [AGENTS.md](../AGENTS.md)。

值得备份的只有主机上的 `app/.env.local` 和 `app/data/`。其余的都能用本手册重新装出来。

## 出了问题怎么办

| 现象 | 原因和处理 |
| --- | --- |
| `gpu.sh` 报 `set LIVE_GPU_HOST=user@host` | 没有指明主机，回到第 1 步 |
| SSH 报 `Permission denied` 或 `Host key verification failed` | 没有配好密钥，或者还没记下主机指纹。用第 1 步的命令验证 |
| `setup` 停在 `== tools`，提示 `missing:` | 按第 2 步的表安装，再执行 `deploy/gpu.sh setup` |
| `setup` 在安装包时报网络错误 | 重新执行即可续上。持续失败时检查主机能否访问 pypi.org 和 download.pytorch.org（`doctor` 的网络一栏） |
| `setup` 在编译 llama.cpp 时报找不到 CUDA | `nvcc` 不在非交互 SSH 的 `PATH` 里，或者 CUDA 工具包与驱动不匹配。`deploy/gpu.sh run "nvcc --version"` 应当有输出 |
| `setup` 在下载模型时失败或很慢 | 重新执行会续传。huggingface.co 不通时用 `HF_ENDPOINT` 指定镜像 |
| `setup` 报磁盘已满 | `deploy/gpu.sh run "df -h /opt/live"` 查看。uv 的下载缓存默认在主机的 `~/.cache/uv`，可以用 `uv cache clean` 清掉。腾出空间后重新执行 |
| `wait` 超时，`llm` 的日志里有 `out of memory` | 显存不够，或者被别的程序占着。`deploy/gpu.sh run "nvidia-smi"` 查看 |
| `wait` 超时，`asr` 或 `tts` 的日志里有 `ModuleNotFoundError` | 环境没装完整，重新执行 `deploy/gpu.sh setup` |
| 网关日志里有 `The local port is unavailable` | 18770 被别的程序占用。`deploy/gpu.sh run "ss -ltnp \| grep 18770"` 找出是谁 |
| `start` 说 `already running`，但服务不应答 | 那个 tmux 会话还在，里面的进程可能卡住了。`deploy/gpu.sh restart <进程名>` |
| 回答很慢，或者总是从“我想想啊”开始 | 主机到云端接口的网络慢。网关日志里的 `model failed` 说明云端调用失败，回答改由本地模型给出 |
| 页面上换不了音色 | 合成进程没起来。`deploy/gpu.sh wait` 通过之后音色列表会自己补上 |
| `phone` 报 `set LIVE_PUBLIC_URL=...` | 主机没有提供端口映射信息，按提示指明外面访问用的地址 |
| 手机打不开链接 | 那个端口没有对外开放，或者被防火墙挡住了。在开发机上执行 `curl -k https://<地址>:<端口>/` 应当返回页面 |

### 显存不够

标准配置需要约 25 GB 显存。24 GB 的卡差一点，16 GB 的卡差得多，都不能直接用。可行的方向是把本地模型换成更小的，它负责判断话轮、回答寒暄、巡检画面和同传；但这些能力都是用现在这个模型测的，换了之后至少要重跑 `tools.reflex_eval` 和 `tools.smoke`。这样的配置没有做过，要不要做由用户决定。

### 在租用的容器主机上

- **数据不一定留得住。** 这类主机重建之后容器里的文件会全部消失。要把整个流程再走一遍，用户记忆和访问码也会重新生成。重要的 `data` 要另行备份。
- **对外的端口是创建时定好的。** 手机入口要用其中空闲的一个，把 `LIVE_PUBLIC_PORT` 设成它在容器里的端口号。
- **登录时可能打印一段说明。** 那是主机提供方给使用者看的，会混在命令输出里。解析输出时取最后一行，或者过滤掉它。

### 用脚本或智能体操作主机时

- 等服务就绪用 `deploy/gpu.sh wait`，等安装完成就重新执行 `deploy/gpu.sh setup`。不要用固定时长的 sleep。
- `deploy/gpu.sh tunnel` 和 `deploy/gpu.sh logs <进程> -f` 不会自己结束，要放到后台运行。其余命令都会返回。
- 在主机上按名字找进程时，`pgrep -f 名字` 会把执行这条命令的 shell 自己也算进去，`pkill -f 名字` 还会把它杀掉。写成 `pgrep -f "[名]字"` 那样的形式，或者用 `ps aux | grep "[n]ame"`。
- 需要长时间运行的命令（评测、长通话测试）用 `nohup ... &` 在主机上后台运行，把输出写进文件，再分次查看。

## 验证过什么，没验证过什么

验证过的：

- 参考主机：Ubuntu 24.04、RTX 5090（32 GB）、驱动 595.99、CUDA 13.2、root 用户、12 核、31 GB 内存。
- 在参考主机上照本手册的命令，在第二个目录（自定义的 `LIVE_BASE`）里演练过一遍。合成环境是全新安装的，llama.cpp 是从指定提交全新编译的。之后停掉原来的服务，从这个目录启动：`wait` 18 秒报告就绪，`tools.smoke` 和 `tools.speech_check` 通过。没有云端密钥、有密钥、`LIVE_FRONT=local` 三种情况各跑了一遍 `tools.smoke`，都通过。
- 那次演练里，主环境和模型是链接已有的，因为主机的磁盘放不下第二份。对主环境另做了两项检查：在全新环境里解析依赖，得到的版本与现有环境完全相同；对已装好的环境重复执行 `setup`，不会改动它。
- 四个模型的指定版本都存在，抽查的文件与已安装的一致。

没有验证过的：

- 在第二台全新的主机上从头到尾装一遍。主环境的全新安装和模型下载这两步，只在最初搭建参考主机时实际跑过，现在的脚本是把当时的命令固定版本后整理出来的。
- 别的发行版、别的 CUDA 版本、非 root 用户。
- 用 `HF_ENDPOINT` 镜像下载。
- 30 GB 以下显存的配置，以及多块显卡。
- DeepSeek 以外的云端模型服务。
- 开发机不是 Linux 的情况。

在这些情况下遇到问题时，以实际的报错为准，并把你做的改动告诉用户。

## 速查

```bash
deploy/gpu.sh doctor                 # 主机够不够格，现在是什么状态
deploy/gpu.sh sync                   # 同步代码
deploy/gpu.sh secrets                # 写入云端模型密钥
deploy/gpu.sh setup                  # 安装，可重复执行
deploy/gpu.sh start && deploy/gpu.sh wait
deploy/gpu.sh run "/opt/live/venv/bin/python -m tools.smoke"    # 必须看到 ALL CHECKS PASSED
deploy/gpu.sh tunnel                 # 保持运行
deploy/gpu.sh open                   # 一次性登录链接
```
