"""An OpenAI-compatible streaming server with a simple latency model of a batching inference engine.

    TTFT        = ttft_ms + prompt_tokens / prefill_tps   (+ time waiting for a batch slot)
    decode step = 1 / decode_tps x (1 + batch_slowdown x (active_requests - 1))

Used by the tests and to dry-run a sweep without any model. Numbers from it describe the model above, not a
real engine.
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse, StreamingResponse

from servebench.config import FakeServerConfig


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class FakeEngine:
    def __init__(self, cfg: FakeServerConfig):
        self.cfg = cfg
        self.active = 0
        self.total = 0
        self.tokens = 0
        self._sem: asyncio.Semaphore | None = None

    def app(self) -> FastAPI:
        app = FastAPI(title="fake-llm")

        @app.get("/health")
        def health() -> dict[str, str]:
            return {"status": "ok"}

        @app.get("/metrics", response_class=PlainTextResponse)
        def metrics() -> str:
            return (f"fake_requests_total {self.total}\nfake_requests_running {self.active}\n"
                    f"fake_generation_tokens_total {self.tokens}\n")

        @app.post("/v1/chat/completions")
        async def chat(request: Request) -> Any:
            body = await request.json()
            prompt = " ".join(str(m.get("content", "")) for m in body.get("messages", []))
            prompt_tokens = max(1, len(prompt) // 4)
            n = int(body.get("max_tokens") or 64)
            if body.get("stream"):
                return StreamingResponse(self._stream(body.get("model", "fake"), prompt_tokens, n),
                                         media_type="text/event-stream")
            async for _ in self._stream(body.get("model", "fake"), prompt_tokens, n):
                pass
            return {"id": f"chatcmpl-{uuid.uuid4().hex[:8]}", "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "tok " * n},
                                 "finish_reason": "length"}],
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n,
                              "total_tokens": prompt_tokens + n}}

        return app

    async def _stream(self, model: str, prompt_tokens: int, n: int) -> AsyncIterator[str]:
        if self._sem is None:
            self._sem = asyncio.Semaphore(self.cfg.max_batch)
        cid = f"chatcmpl-{uuid.uuid4().hex[:8]}"
        async with self._sem:
            self.active += 1
            self.total += 1
            try:
                # Sleep until absolute deadlines rather than for fixed intervals: OS timers are coarse (about
                # 15 ms on Windows), and deadlines keep the average token rate right despite that.
                loop = asyncio.get_running_loop()
                due = loop.time() + self.cfg.ttft_ms / 1000 + prompt_tokens / self.cfg.prefill_tps
                for i in range(n):
                    if i:
                        due += 1 / self.cfg.decode_tps * (1 + self.cfg.batch_slowdown * (self.active - 1))
                    await asyncio.sleep(max(0.0, due - loop.time()))
                    self.tokens += 1
                    chunk = {"id": cid, "object": "chat.completion.chunk", "model": model,
                             "choices": [{"index": 0, "delta": {"content": "tok "}}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
                usage = {"prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n}
                yield f"data: {json.dumps({'id': cid, 'choices': [], 'usage': usage})}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                self.active -= 1


@contextmanager
def running(cfg: FakeServerConfig, port: int | None = None) -> Iterator[str]:
    """Run a fake engine in a background thread; yields its base URL (http://127.0.0.1:<port>/v1)."""
    port = port or free_port()
    server = uvicorn.Server(uvicorn.Config(FakeEngine(cfg).app(), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("fake server did not start")
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
