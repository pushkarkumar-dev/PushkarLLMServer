"""
Pushkar LLM Load Balancer
=========================

A tiny OpenAI-compatible load balancer for a fleet of vLLM workers.

  * Workers register themselves:   POST /register   (and send POST /heartbeat every 2s)
  * Clients talk to one endpoint:  POST /v1/chat/completions   (streaming supported)
  * Humans watch the dashboard:    GET  /

Run:
    python balancer/server.py --port 8000
"""

import argparse
import asyncio
import itertools
import sys
import time
from collections import deque
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

sys.stdout.reconfigure(line_buffering=True)  # show logs immediately, even when piped

HEARTBEAT_TIMEOUT = 10  # seconds without a heartbeat -> backend marked offline
STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Pushkar LLM Load Balancer")
client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5.0))

# id -> backend info (url, gpu stats, counters...)
backends: dict[str, dict] = {}
recent_requests: deque = deque(maxlen=30)
rr_counter = itertools.count()
STRATEGY = "round_robin"  # or "least_busy"


# --------------------------------------------------------------------------- #
# Worker registration
# --------------------------------------------------------------------------- #
@app.post("/register")
async def register(info: dict):
    backend_id = info["id"]
    old = backends.get(backend_id, {})
    backends[backend_id] = {
        **info,
        "inflight": 0,
        "total": old.get("total", 0),
        "errors": old.get("errors", 0),
        "registered_at": time.time(),
        "last_seen": time.time(),
    }
    print(f"[+] registered {backend_id} -> {info['url']} ({info.get('gpu_name')})")
    return {"ok": True}


@app.post("/heartbeat")
async def heartbeat(info: dict):
    b = backends.get(info["id"])
    if b is None:
        # Balancer restarted and forgot this worker -> ask it to register again.
        raise HTTPException(404, "unknown backend, please register")
    b.update(info.get("stats", {}))
    b["last_seen"] = time.time()
    return {"ok": True}


@app.post("/deregister")
async def deregister(info: dict):
    if backends.pop(info["id"], None):
        print(f"[-] deregistered {info['id']}")
    return {"ok": True}


def is_online(b: dict) -> bool:
    return time.time() - b["last_seen"] < HEARTBEAT_TIMEOUT


def pick_backend() -> dict:
    online = sorted((b for b in backends.values() if is_online(b)), key=lambda b: b["id"])
    if not online:
        raise HTTPException(503, "no healthy backends registered")
    if STRATEGY == "least_busy":
        fewest = min(b["inflight"] for b in online)
        online = [b for b in online if b["inflight"] == fewest]
    return online[next(rr_counter) % len(online)]


# --------------------------------------------------------------------------- #
# OpenAI-compatible proxy
# --------------------------------------------------------------------------- #
@app.get("/v1/models")
async def list_models():
    seen = {}
    for b in backends.values():
        if is_online(b):
            seen[b["model"]] = {"id": b["model"], "object": "model", "owned_by": "pushkar-llm"}
    return {"object": "list", "data": list(seen.values())}


@app.api_route("/v1/{path:path}", methods=["POST"])
async def proxy(path: str, request: Request):
    backend = pick_backend()
    body = await request.body()
    headers = {"content-type": request.headers.get("content-type", "application/json")}

    backend["inflight"] += 1
    backend["total"] += 1
    started = time.time()
    entry = {"time": started, "backend": backend["id"], "path": f"/v1/{path}",
             "status": None, "duration": None}
    recent_requests.appendleft(entry)
    print(f"--> /v1/{path} routed to {backend['id']}")

    try:
        upstream_req = client.build_request("POST", f"{backend['url']}/v1/{path}",
                                            content=body, headers=headers)
        upstream = await client.send(upstream_req, stream=True)
    except httpx.HTTPError as e:
        backend["inflight"] -= 1
        backend["errors"] += 1
        entry.update(status=502, duration=time.time() - started)
        return JSONResponse({"error": f"backend {backend['id']} unreachable: {e}"}, 502)

    entry["status"] = upstream.status_code

    async def relay():
        # Pass bytes straight through: works for both normal and streaming (SSE) responses.
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            # Runs on normal completion AND when the client disconnects mid-stream
            # (e.g. "Stop" in Open WebUI). Closing the upstream connection makes vLLM
            # abort the request; otherwise it keeps generating with nobody listening.
            await upstream.aclose()
            backend["inflight"] -= 1
            entry["duration"] = time.time() - started

    return StreamingResponse(
        relay(),
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type"),
        headers={"x-backend": backend["id"]},
    )


# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #
@app.get("/")
async def dashboard():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
async def status():
    now = time.time()
    return {
        "strategy": STRATEGY,
        "backends": [
            {**b, "online": is_online(b), "seen_ago": round(now - b["last_seen"], 1)}
            for b in sorted(backends.values(), key=lambda b: b["id"])
        ],
        "recent": list(recent_requests),
        "now": now,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--strategy", choices=["round_robin", "least_busy"], default="round_robin")
    args = parser.parse_args()
    STRATEGY = args.strategy
    print(f"Load balancer on http://{args.host}:{args.port}  (strategy: {STRATEGY})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
