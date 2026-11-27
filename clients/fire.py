"""
Fire N chat requests at the load balancer at the same time and show which GPU served each.

    python clients/fire.py --url http://<linux-box-ip>:8000 -n 9
"""

import argparse
import asyncio
import time

import httpx

PROMPTS = [
    "Explain how a load balancer works in 3 sentences.",
    "Write a haiku about GPUs.",
    "What is the difference between a process and a thread?",
    "Give me 5 tips for learning Python.",
    "Explain KV cache in LLM inference simply.",
]


async def one(client, url, i):
    t = time.time()
    r = await client.post(f"{url}/v1/chat/completions", json={
        "model": "qwen3.5-9b",
        "messages": [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}],
        "max_tokens": 512,
    })
    tokens = r.json().get("usage", {}).get("completion_tokens", "?")
    print(f"#{i:<3} {r.headers.get('x-backend', '?'):<8} {r.status_code}  "
          f"{time.time() - t:5.1f}s  {tokens} tokens")


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("-n", type=int, default=9, help="number of concurrent requests")
    args = p.parse_args()
    async with httpx.AsyncClient(timeout=300) as client:
        await asyncio.gather(*(one(client, args.url, i) for i in range(args.n)))


asyncio.run(main())
