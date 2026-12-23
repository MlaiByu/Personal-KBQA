import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.config import settings
from app.services import llm


def test_build_messages_wraps_context_and_history():
    history = [
        {"role": "user", "content": f"h{i}"} for i in range(12)
    ] + [{"role": "assistant", "content": "a"}]

    messages = llm.build_messages(
        "问题",
        [{"text": "资料正文", "title": "文档", "source": "a.md"}],
        history,
    )

    assert messages[0]["role"] == "system"
    assert "参考资料" in messages[0]["content"]
    assert len(messages) == 1 + 10 + 1
    assert messages[-1]["role"] == "user"
    assert "<参考资料>" in messages[-1]["content"]
    assert "资料正文" in messages[-1]["content"]
    assert messages[-1]["content"].endswith("问题：问题")


def test_retry_helpers(monkeypatch):
    monkeypatch.setattr(settings, "LLM_MAX_RETRIES", 0)
    assert llm._max_attempts() == 1

    monkeypatch.setattr(settings, "LLM_MAX_RETRIES", 2)
    assert llm._max_attempts() == 3

    assert llm._retryable_status(408)
    assert llm._retryable_status(429)
    assert llm._retryable_status(500)
    assert llm._retryable_status(503)
    assert not llm._retryable_status(400)
    assert not llm._retryable_status(401)
    assert not llm._retryable_status(404)


class _FakeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def _json(self, status, payload):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        state = self.server.state
        state["count"] += 1

        if state["force_status"]:
            self._json(state["force_status"], {"message": "denied"})
            return
        if state["count"] <= state["fail"]:
            self._json(500, {"message": "boom"})
            return

        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for text in ("你", "好"):
                chunk = json.dumps(
                    {"choices": [{"delta": {"content": text}}]},
                    ensure_ascii=False,
                )
                self.wfile.write(("data: " + chunk + "\n\n").encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        self._json(200, {"choices": [{"message": {"content": "重试成功"}}]})


@pytest.fixture
def fake_llm_server(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeHandler)
    server.state = {"count": 0, "fail": 2, "force_status": None}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    port = server.server_address[1]
    monkeypatch.setattr(settings, "LLM_BASE_URL", f"http://127.0.0.1:{port}/v1")
    monkeypatch.setattr(settings, "LLM_API_KEY", "test")
    monkeypatch.setattr(settings, "LLM_MODEL", "test")
    monkeypatch.setattr(settings, "LLM_MAX_RETRIES", 2)
    monkeypatch.setattr(llm, "_RETRY_BASE_DELAY", 0.01)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    yield server

    server.shutdown()
    server.server_close()


def test_generate_retries_500_then_succeeds(fake_llm_server):
    fake_llm_server.state.update(count=0, fail=2, force_status=None)

    answer = asyncio.run(llm.generate([{"role": "user", "content": "hi"}]))

    assert answer == "重试成功"
    assert fake_llm_server.state["count"] == 3


def test_stream_retries_before_first_token(fake_llm_server):
    fake_llm_server.state.update(count=0, fail=2, force_status=None)

    async def collect():
        return "".join([
            token async for token in llm.stream_complete("q", [{"text": "ctx"}])
        ])

    assert asyncio.run(collect()) == "你好"
    assert fake_llm_server.state["count"] == 3


def test_401_is_not_retried(fake_llm_server):
    fake_llm_server.state.update(count=0, fail=0, force_status=401)

    with pytest.raises(llm.LLMError):
        asyncio.run(llm.generate([{"role": "user", "content": "hi"}]))

    assert fake_llm_server.state["count"] == 1
