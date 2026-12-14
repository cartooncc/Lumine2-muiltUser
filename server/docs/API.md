<h1 align="center">API Guide</h1>
<p align="center">Requests, action output and session management</p>
<p align="center"><strong>English</strong> · <a href="API.zh-CN.md">简体中文</a></p>
<p align="center"><a href="../README.md">Server</a> · <a href="INSTALL.md">Installation</a> · <a href="CONFIGURATION.md">Configuration</a></p>

Run the examples from `server/` after installing and starting the service.

<a id="using-the-server"></a>

## 1. Send the Current Frame

The default is one session. In [multi-player mode](#players), each key has a private history and KV cache. Send the **system prompt and current user turn (one frame)** with each request; earlier turns in `messages` are ignored.

Prepare `frame.jpg` in the `server/` directory and run this example after the server is ready. The [training prompt template](../sash/assets/default_prompt.txt) requires two replacements: `<thinking_mode>` is `Adaptive Thinking` for the default mode or `Instant` for `--no-reasoning`; `<instruction>` is your task.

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

## 2. Read the Response

A reply contains an optional thought followed by one action covering **six 33 ms slices**:

```text
<|thought_start|>…<|thought_end|><|action_start|>dx dy wheel<|action_sep|>keys<|action_sep|>…<|action_sep|>keys<|action_end|>
```

`dx dy wheel` is the total mouse movement over the six slices; each slice lists the keys held. `sash.protocol.action_validation.parse_output(reply)` returns `(thought, actions)` or raises `ValueError` for an invalid reply.

## 3. Manage the Session

A changed system prompt, `POST /reset`, or 10 seconds of inactivity by default starts a new session. The idle timeout is configurable. An overlapping turn or reset for the same session receives **HTTP 409**.

<a id="players"></a>

### Multiple players on one GPU

From the installed `server/` directory, create two random tokens once. This command refuses to overwrite an existing file.

```bash
(umask 077; set -C; python3 -c 'import secrets; print(secrets.token_urlsafe(32), secrets.token_urlsafe(32), sep="\n")' > players.keys)
```

Use one unique key per player, 32–128 letters, digits, underscores or hyphens. Privately give each person only their own line. Sharing a key shares history and reset permissions. Restart after editing the file. Restarting clears all sessions.

Start with two players and a short action window.

```bash
SERVER_HOST=127.0.0.1 MAX_LEN=32768 SERVER_MAX_OUTPUT_TOKENS=512 \
  bash start.sh --player-keys players.keys --no-reasoning --action-window-frames 24
```

On each client machine keep an SSH tunnel open with `ssh -N -L 8000:127.0.0.1:8000 user@server` using your own account and host, or use an HTTPS proxy. Keep keys and frames off plaintext public connections. Set these values in each player's `client/.env`, replacing the placeholder. Existing environment variables take precedence. Launch Client as usual.

```dotenv
MODEL_API_URL=http://127.0.0.1:8000
MODEL_API_KEY=YOUR_OWN_KEY
```

**Before connecting players**, use two dedicated, unused test keys and run this command in a second terminal in `server/`. It sends bundled 720p frames concurrently, validates actions and turn counts, checks reset isolation and resets both test sessions. It reports per-player end-to-end p50, p95 and maximum queue time. Replace test keys with live keys and restart.

```bash
.venv/bin/python -m tests.bench_players --player-keys players.keys --rounds 20
```

- Each key reserves private KV, GDN, MTP and CUDA graph memory at startup, even when idle. Weights load once. Image preprocessing can overlap. One worker serves whole turns in ready order. Long reasoning turns delay other players and the 200 ms target may be missed. If VRAM runs short, reduce the key count or lower `MAX_LEN` and shorten the frame window.
- Requires the defaults `TP_SIZE=1` and `VISION_FEATURE_CACHE=0`. For reasoning, replace `--no-reasoning` above with `--reasoning --reasoning-history-rounds 3 --force-thinking-steps 24`. Omitting `--player-keys` keeps the original unauthenticated single session.
- Client sends `Authorization: Bearer <key>` to all three endpoints. Missing or invalid keys receive 401. Reset and inactivity apply to the caller alone. Health reports the caller's `session_busy` and the configured `player_slots`. Non-streaming `X-Evaluation-Timing` includes `queue_ms` after preprocessing. Restrict server logs to administrators because they include player numbers, actions and reply previews.

<details>
<summary><strong>API endpoints and request options</strong></summary>

| Endpoint / field | Meaning |
|---|---|
| `POST /v1/chat/completions` | OpenAI-style chat completion; `stream: true` returns SSE after the entire turn has been validated |
| `max_tokens` / `max_completion_tokens` | Output budget; default 512 |
| `action_only` | `true` skips thinking for this request; always on with `--no-reasoning` |
| `include_reasoning_context` | `true` includes the retained reasoning history in the response; reasoning mode only |
| `POST /reset` | Drop the session |
| `GET /health` | Engine, mode, cache and kernel status |

For the rank serving the HTTP API (`tp_rank`), `/health` and the startup log report `gpu` (name), `gpu_device_index` (process-local CUDA or HIP index), `gpu_uuid`, and `gpu_pci_address` (PCI domain, bus and slot). The UUID and PCI address can be `null` when the runtime does not provide them.

</details>
