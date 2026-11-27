# Pushkar LLM Server

Run **Qwen3.5-9B (NVFP4)** on 3 GPUs and put one **load balancer** in front of them.
Workers register with the balancer by themselves. Clients (Open WebUI, opencode,
curl) talk to a single OpenAI-compatible endpoint.

```
Mac Studio ──► Load Balancer :8000 ──┬──► gpu0  vLLM :8100  (RTX 5090 Laptop, 24 GB)
 (client)      + dashboard           ├──► gpu1  vLLM :8101  (RTX 5090, 32 GB)
                                     └──► gpu2  vLLM :8102  (RTX 5090, 32 GB)
```

```
balancer/server.py        load balancer + dashboard (FastAPI)
balancer/static/index.html dashboard UI
worker/run_worker.py      starts vLLM on one GPU, registers + heartbeats
clients/fire.py           sends N requests at once (for the demo)
```

## 1. Install (on the GPU box)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Start the load balancer

```bash
python balancer/server.py --port 8000
# optional: --strategy least_busy   (default: round_robin)
```

Open the dashboard at **http://localhost:8000**.

## 3. Start the workers (one terminal each)

```bash
python worker/run_worker.py --gpu 0 --port 8100
python worker/run_worker.py --gpu 1 --port 8101
python worker/run_worker.py --gpu 2 --port 8102
```

Start them one after another. The first run downloads the model, and loading three
at once can run out of system RAM. Each worker shows up on the dashboard once vLLM
is healthy.

Useful options:

| flag | default | meaning |
|---|---|---|
| `--vram-gb` | `12` | VRAM budget for vLLM on that GPU (turned into `--gpu-memory-utilization`) |
| `--max-model-len` | `32768` | context length |
| `--max-num-seqs` | `32` | max concurrent requests per GPU (vLLM's default of 256 doesn't fit in 12 GB) |

Workers run with `--language-model-only` (text chat only, no vision encoder) to save VRAM.
With 12 GB each worker holds about 35k tokens of KV cache.
| `--model` | `RishabhSinha/Qwen3.5-9B-NVFP4` | any HF model id |
| `--balancer` | `http://127.0.0.1:8000` | where to register |
| `-- <args>` | | extra args passed to `vllm serve` |

All workers serve the model as **`qwen3.5-9b`**.

## Stopping the servers

In a terminal where a server is running, press **Ctrl+C**. A worker then deregisters from
the balancer (it leaves the dashboard at once), stops vLLM and frees the GPU.

For servers running in the background, run these from any terminal:

```bash
# Stop all three workers cleanly (same as Ctrl+C)
pkill -INT -f worker/run_worker.py

# Stop just one GPU's worker
pkill -INT -f "run_worker.py --gpu 1"

# Stop the load balancer
pkill -INT -f balancer/server.py
```

Check that everything stopped and the VRAM is free:

```bash
ps aux | grep -E "run_worker|vllm serve|balancer/server" | grep -v grep   # prints nothing
nvidia-smi --query-gpu=index,memory.used --format=csv
```

- Stop the worker rather than `vllm serve` itself. Killing vLLM directly also works
  (the worker notices and cleans up), but stopping the worker is the tidy way.
- Order doesn't matter. Without a balancer, workers keep retrying until it's back;
  a stopped worker is marked offline after 10 s, or removed at once on Ctrl+C.
- Last resort if something hangs: `pkill -9 -f "vllm serve"`. It frees the GPU
  immediately but skips the clean shutdown.

## 4. Chat from the Mac Studio

Endpoint: `http://<linux-box-ip>:8000/v1`, model `qwen3.5-9b`, any API key.

```bash
curl http://<linux-box-ip>:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"qwen3.5-9b","messages":[{"role":"user","content":"Hello!"}]}'

python clients/fire.py --url http://<linux-box-ip>:8000 -n 9   # 9 requests at once
```

**Open WebUI:** Settings → Connections → OpenAI API → URL `http://<linux-box-ip>:8000/v1`.

**opencode** (`~/.config/opencode/opencode.json`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "pushkar": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Pushkar LLM Cluster",
      "options": { "baseURL": "http://<linux-box-ip>:8000/v1" },
      "models": { "qwen3.5-9b": { "name": "Qwen3.5 9B (3x GPU)" } }
    }
  }
}
```

Watch the GPUs while requests run: `watch -n 0.5 nvidia-smi` (or `nvtop`) next to the dashboard.

## WSL2 note: reaching the balancer from the Mac

By default WSL2 is behind NAT, so the Mac can't reach port 8000 over the LAN.

**Easiest: Tailscale.** If Tailscale runs inside WSL and on the Mac, use the WSL machine's
tailnet address (`tailscale ip -4`, e.g. `http://100.x.y.z:8000`). No Windows changes needed.

Otherwise, either:

- **Mirrored networking** (simplest). Put this in `C:\Users\<you>\.wslconfig`, then run `wsl --shutdown`:
  ```ini
  [wsl2]
  networkingMode=mirrored
  ```
- **Or a port proxy** (PowerShell as admin):
  ```powershell
  netsh interface portproxy add v4tov4 listenport=8000 listenaddress=0.0.0.0 connectport=8000 connectaddress=<wsl-ip>
  ```

Then allow inbound TCP 8000 in Windows Firewall. Use the **Windows** machine's LAN IP from the Mac.

## API

| endpoint | used by |
|---|---|
| `POST /v1/*` | clients (proxied to a backend; response header `x-backend` says which) |
| `GET /v1/models` | clients |
| `POST /register`, `/heartbeat`, `/deregister` | workers |
| `GET /api/status` | dashboard |
