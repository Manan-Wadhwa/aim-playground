"""A fake OpenAI-compatible model server on 127.0.0.1, standing in for `vllm serve` on a GPU box.

It answers ``GET /v1/models`` and ``POST /v1/chat/completions`` (a call of the first offered tool
with every numeric argument 1, else the text "OK"), checks the bearer key when one is set, and
keeps every request it saw (`seen`), so tests can assert what was sent and with which key.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

SERVED = "Qwen/Qwen2.5-7B-Instruct"


class FakeModelServer:
    """`with FakeModelServer(key="...") as server:` then use `server.base_url`."""

    def __init__(self, *, key: str | None = None, models: tuple[str, ...] = (SERVED,),
                 delay: float = 0.0, status: int | None = None) -> None:  # fmt: skip
        self.key, self.models, self.delay, self.status = key, models, delay, status
        self.seen: list[dict[str, Any]] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # keep test output quiet
                return

            def _answer(self, status: int, body: Any) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _handle(self, body: Any) -> None:
                auth = self.headers.get("Authorization")
                owner.seen.append({"method": self.command, "path": self.path, "auth": auth,
                                   "body": body})  # fmt: skip
                if owner.delay:
                    time.sleep(owner.delay)
                if owner.status is not None:
                    return self._answer(owner.status, {"error": {"message": "broken on purpose"}})
                if owner.key is not None and auth != f"Bearer {owner.key}":
                    return self._answer(401, {"error": {"message": "Unauthorized"}})
                if self.command == "GET" and self.path == "/v1/models":
                    return self._answer(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {"id": m, "object": "model", "owned_by": "vllm"}
                                for m in owner.models
                            ],
                        },
                    )
                if self.command == "POST" and self.path == "/v1/chat/completions":
                    return self._answer(200, owner.completion(body))
                return self._answer(404, {"error": {"message": "Not Found"}})

            def do_GET(self) -> None:
                self._handle(None)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                self._handle(json.loads(self.rfile.read(length) or b"{}"))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def completion(self, body: dict[str, Any]) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": "OK"}
        finish = "stop"
        tools = body.get("tools") or []
        if tools:
            fn = tools[0]["function"]
            props = (fn.get("parameters") or {}).get("properties") or {}
            args = {k: 1 if v.get("type") in ("integer", "number") else "x"
                    for k, v in props.items()}  # fmt: skip
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"call_{len(self.seen)}", "type": "function",
                "function": {"name": fn["name"], "arguments": json.dumps(args)}}]}  # fmt: skip
            finish = "tool_calls"
        return {"id": f"chatcmpl-{len(self.seen)}", "object": "chat.completion",
                "created": 1766707200, "model": body.get("model", SERVED),
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}}  # fmt: skip

    def chats(self) -> list[dict[str, Any]]:
        return [r for r in self.seen if r["path"] == "/v1/chat/completions"]

    def __enter__(self) -> FakeModelServer:
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=10)
