<h1 align="center">API 使用指南</h1>
<p align="center">请求格式、动作输出与会话管理</p>
<p align="center"><a href="API.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../README.zh-CN.md">服务端首页</a> · <a href="INSTALL.zh-CN.md">安装指南</a> · <a href="CONFIGURATION.zh-CN.md">配置附录</a></p>

以下示例在 `server/` 目录执行，需先完成安装并启动服务。

<a id="using-the-server"></a>

## 1. 发送当前帧

默认使用一个会话。启用[多玩家模式](#players)后，每个密钥有独立的历史和 KV 缓存。每次请求只需发送**系统提示词和当前用户轮次（一帧）**；`messages` 中更早的轮次会被忽略。

在 `server/` 目录准备 `frame.jpg`，等待服务就绪后运行以下示例。[训练时的提示词模板](../sash/assets/default_prompt.txt)需要替换两处占位符：默认模式将 `<thinking_mode>` 设为 `Adaptive Thinking`，`--no-reasoning` 模式设为 `Instant`；`<instruction>` 填写当前任务。

```python
import base64, json, urllib.request
from pathlib import Path

system = (Path("sash/assets/default_prompt.txt").read_text(encoding="utf-8")
          .replace("<thinking_mode>", "Adaptive Thinking")
          .replace("<instruction>", "Find the car."))
frame = base64.b64encode(Path("frame.jpg").read_bytes()).decode()
body = {
    "messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + frame}},
        ]},
    ],
    "max_tokens": 512,
}
request = urllib.request.Request("http://localhost:8000/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(request))["choices"][0]["message"]["content"])
```

## 2. 解析回复

回复由可选的思考内容和一组动作构成，动作覆盖接下来的 **6 个 33 ms 时间片**：

```text
<|thought_start|>…<|thought_end|><|action_start|>dx dy wheel<|action_sep|>keys<|action_sep|>…<|action_sep|>keys<|action_end|>
```

`dx dy wheel` 表示六个时间片内的鼠标总位移，每个时间片列出保持按下的按键。`sash.protocol.action_validation.parse_output(reply)` 返回 `(thought, actions)`；回复格式不合法时抛出 `ValueError`。

## 3. 管理会话

系统提示词发生变化、调用 `POST /reset`，或达到空闲超时（默认 10 秒）时，会开始新会话。空闲超时可配置。同一会话有未完成的推理或重置时，重复请求返回 **HTTP 409**。

<a id="players"></a>

### 单卡多玩家

在安装好的 `server/` 目录中执行。首次部署时生成两个随机密钥，下面的命令会拒绝覆盖已有文件。

```bash
(umask 077; set -C; python3 -c 'import secrets; print(secrets.token_urlsafe(32), secrets.token_urlsafe(32), sep="\n")' > players.keys)
```

每行对应一个玩家，密钥由 32 至 128 个英文字母、数字、下划线或连字符组成。只把对应的那一行私下发给本人。不要共享密钥，持有同一个密钥的客户端会共用历史和重置权限。修改文件后重启服务，重启会清空所有会话。

先用较短的动作窗口运行双人测试。

```bash
SERVER_HOST=127.0.0.1 MAX_LEN=32768 SERVER_MAX_OUTPUT_TOKENS=512 \
  bash start.sh --player-keys players.keys --no-reasoning --action-window-frames 24
```

每台玩家电脑各自执行 `ssh -N -L 8000:127.0.0.1:8000 user@server`，替换为实际用户名和服务器地址，保持隧道运行。也可使用 HTTPS 反向代理。请勿通过公网明文传输密钥或画面。把下面两项写入各自的 `client/.env`，替换密钥后按原流程启动客户端。已有环境变量优先。

```dotenv
MODEL_API_URL=http://127.0.0.1:8000
MODEL_API_KEY=YOUR_OWN_KEY
```

**在玩家连接前测试**。在服务器的另一个终端进入 `server/`。测试要求两个尚未使用的专用密钥，会并发发送自带的 720p 样例帧、检查动作、核对会话计数，并依次重置两个测试会话。输出每位玩家的端到端 p50、p95 和最长排队时间。测试后换成正式密钥并重启。

```bash
.venv/bin/python -m tests.bench_players --player-keys players.keys --rounds 20
```

- **资源与延迟**。每个密钥在启动时分配独立的 KV、GDN、MTP 缓存和 CUDA 图，空闲重置不会释放预留显存。模型权重只加载一次。各客户端可以同时上传和预处理画面，GPU 按就绪顺序逐轮执行。长思考会让后续玩家等待，无法保证每人每帧都在 200 ms 内返回。显存不足时减少密钥数量或降低 `MAX_LEN`，同步缩短帧窗口。
- **模式**。仅支持 `TP_SIZE=1` 和 `VISION_FEATURE_CACHE=0`，均为默认值。启用思考可把示例中的 `--no-reasoning` 换为 `--reasoning --reasoning-history-rounds 3 --force-thinking-steps 24`。不传 `--player-keys` 时保留原来的无鉴权单会话模式。
- **接口**。客户端自动为推理、`/reset`、`/health` 添加 `Authorization: Bearer <key>`。缺少或无效密钥返回 401。重置和空闲超时只影响当前玩家。`/health` 的 `session_busy` 表示本玩家是否有请求，`player_slots` 是配置的总人数。非流式响应头 `X-Evaluation-Timing` 中的 `queue_ms` 是预处理后等待 GPU 的时间。服务器日志包含玩家编号、动作和回复片段，仅供管理员查看。

<details>
<summary><strong>API 接口与请求选项</strong></summary>

| 接口 / 字段 | 说明 |
|---|---|
| `POST /v1/chat/completions` | OpenAI 风格的对话补全；`stream: true` 使用 SSE，但会先校验完整轮次再发送内容 |
| `max_tokens` / `max_completion_tokens` | 输出 token 预算，默认 512 |
| `action_only` | 设为 `true` 时，本次请求跳过思考；`--no-reasoning` 模式下始终启用 |
| `include_reasoning_context` | 设为 `true` 时，响应包含保留的思考历史；仅用于思考模式 |
| `POST /reset` | 清空当前会话 |
| `GET /health` | 查看引擎、模式、缓存与内核状态 |

`/health` 与启动日志报告 HTTP 服务所在的推理进程（`tp_rank`）使用的显卡，包括 `gpu`（名称）、`gpu_device_index`（进程内 CUDA 或 HIP 设备编号）、`gpu_uuid` 和 `gpu_pci_address`（PCI 域、总线和设备槽位）。运行时未提供 UUID 或 PCI 地址时，对应字段为 `null`。

</details>
