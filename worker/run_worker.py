"""
Pushkar LLM Worker
==================

Starts one vLLM server pinned to one GPU, then registers it with the load balancer
and keeps sending heartbeats (with live GPU stats) until you press Ctrl+C.

    python worker/run_worker.py --gpu 0 --port 8100
    python worker/run_worker.py --gpu 1 --port 8101
    python worker/run_worker.py --gpu 2 --port 8102

Anything after `--` is passed straight to `vllm serve`, e.g.
    python worker/run_worker.py --gpu 0 --port 8100 -- --enforce-eager
"""

import argparse
import os
import signal
import socket
import subprocess
import sys
import time

import httpx

sys.stdout.reconfigure(line_buffering=True)  # show logs immediately, even when piped

DEFAULT_MODEL = "RishabhSinha/Qwen3.5-9B-NVFP4"  # NVFP4 build of Qwen/Qwen3.5-9B (Blackwell)
SERVED_NAME = "qwen3.5-9b"                        # the model name clients will use


def gpu_stats(gpu: int) -> dict:
    """Read live stats for one GPU from nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", str(gpu),
             "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        name, util, used, total = [x.strip() for x in out.split(",")]
        return {"gpu_name": name, "gpu_util": int(util),
                "mem_used_mb": int(used), "mem_total_mb": int(total)}
    except Exception:
        return {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, required=True, help="GPU index as shown by nvidia-smi")
    p.add_argument("--port", type=int, required=True, help="port for this vLLM server")
    p.add_argument("--balancer", default="http://127.0.0.1:8000", help="load balancer URL")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--name", help="worker name shown on the dashboard (default: gpu<N>)")
    p.add_argument("--vram-gb", type=float, default=12, help="VRAM budget for vLLM on this GPU")
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--max-num-seqs", type=int, default=32, help="max concurrent requests per GPU")
    p.add_argument("--advertise-host", default="127.0.0.1",
                   help="address the balancer should use to reach this worker")
    p.add_argument("--vllm-bin", default="vllm")
    args, extra = p.parse_known_args()
    extra = [a for a in extra if a != "--"]

    worker_id = args.name or f"gpu{args.gpu}"
    url = f"http://{args.advertise_host}:{args.port}"

    # vLLM reserves a *fraction* of the GPU, so turn our GB budget into that fraction.
    stats = gpu_stats(args.gpu)
    total_gb = stats.get("mem_total_mb", 32 * 1024) / 1024
    mem_fraction = round(min(0.95, args.vram_gb / total_gb), 3)

    cmd = [
        args.vllm_bin, "serve", args.model,
        "--host", "0.0.0.0", "--port", str(args.port),
        "--served-model-name", SERVED_NAME,
        "--gpu-memory-utilization", str(mem_fraction),
        "--max-model-len", str(args.max_model_len),
        "--max-num-seqs", str(args.max_num_seqs),
        "--language-model-only",  # text chat only: skip the vision encoder, saves VRAM
        "--reasoning-parser", "qwen3",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
        *extra,
    ]
    env = {
        **os.environ,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",       # make CUDA numbering match nvidia-smi
        "CUDA_VISIBLE_DEVICES": str(args.gpu),   # this process only sees one GPU
    }

    print(f"[{worker_id}] GPU {args.gpu}: {stats.get('gpu_name', '?')} "
          f"({total_gb:.0f} GB) -> using {args.vram_gb} GB ({mem_fraction:.0%})")
    print(f"[{worker_id}] starting: {' '.join(cmd)}\n")
    vllm = subprocess.Popen(cmd, env=env)

    def shutdown(*_):
        print(f"\n[{worker_id}] shutting down...")
        try:
            httpx.post(f"{args.balancer}/deregister", json={"id": worker_id}, timeout=2)
        except httpx.HTTPError:
            pass
        vllm.terminate()
        try:
            vllm.wait(timeout=30)
        except subprocess.TimeoutExpired:
            vllm.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # 1) Wait until vLLM has loaded the model and is answering /health.
    print(f"[{worker_id}] waiting for vLLM to become healthy (first run downloads the model)...")
    while True:
        if vllm.poll() is not None:
            print(f"[{worker_id}] vLLM exited with code {vllm.returncode}")
            sys.exit(1)
        try:
            if httpx.get(f"http://127.0.0.1:{args.port}/health", timeout=2).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(2)

    info = {"id": worker_id, "url": url, "model": SERVED_NAME, "gpu_index": args.gpu,
            "hostname": socket.gethostname(), **gpu_stats(args.gpu)}

    def register() -> bool:
        try:
            httpx.post(f"{args.balancer}/register", json=info, timeout=3).raise_for_status()
            print(f"[{worker_id}] registered with balancer at {args.balancer}")
            return True
        except httpx.HTTPError as e:
            print(f"[{worker_id}] balancer not reachable ({e.__class__.__name__}), retrying...")
            return False

    # 2) Register, then heartbeat forever. Re-register if the balancer forgot us.
    registered = register()
    while vllm.poll() is None:
        time.sleep(2)
        if not registered:
            registered = register()
            continue
        try:
            r = httpx.post(f"{args.balancer}/heartbeat",
                           json={"id": worker_id, "stats": gpu_stats(args.gpu)}, timeout=3)
            if r.status_code == 404:
                registered = register()
        except httpx.HTTPError:
            registered = False

    print(f"[{worker_id}] vLLM exited with code {vllm.returncode}")
    shutdown()


if __name__ == "__main__":
    main()
