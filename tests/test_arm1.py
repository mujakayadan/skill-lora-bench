"""Unit tests for OpenAIInferenceClient, MockInferenceTransport, and Arm 1 runner."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from skill_lora_bench.arm1 import evaluate_response, run_arm1
from skill_lora_bench.inference import (
    InferenceClientError,
    InferenceRequest,
    MockInferenceTransport,
    OpenAIInferenceClient,
)
from skill_lora_bench.models import BenchmarkManifest, EvalCase, ModelRef, RunTrace, SkillDoc
from skill_lora_bench.security import REDACTED

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


@contextmanager
def _loopback_openai_server(
    responder: type[BaseHTTPRequestHandler],
) -> Generator[str]:
    server = HTTPServer(("127.0.0.1", 0), responder)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_openai_client_success_and_payload_shape() -> None:
    captured: dict[str, object] = {}
    auth_sentinel = "loopback-inference-" + "val-123"

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            captured["path"] = self.path
            captured["auth"] = self.headers.get("Authorization")
            captured["body"] = json.loads(raw)
            response_body = json.dumps(
                {
                    "model": "qwen-2.5-7b-instruct",
                    "choices": [{"message": {"role": "assistant", "content": "gh pr create"}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 14, "ttft_ms": 18.5},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response_body)))
            self.end_headers()
            self.wfile.write(response_body)

        def log_message(self, format: str, *args: object) -> None:
            return

    with _loopback_openai_server(Handler) as base_url:
        client = OpenAIInferenceClient(base_url=f"{base_url}/vllm", api_key=auth_sentinel)
        resp = client.complete(
            InferenceRequest(
                model="Qwen/Qwen2.5-7B-Instruct",
                system_prompt="Follow skill",
                user_prompt="Create PR",
                seed=11,
                temperature=0.0,
                max_tokens=256,
            )
        )

    assert captured["path"] == "/vllm/v1/chat/completions"
    assert captured["auth"] == f"Bearer {auth_sentinel}"
    assert captured["body"] == {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "messages": [
            {"role": "system", "content": "Follow skill"},
            {"role": "user", "content": "Create PR"},
        ],
        "seed": 11,
        "temperature": 0.0,
        "max_tokens": 256,
    }
    assert resp.text == "gh pr create"
    assert resp.input_tokens == 120
    assert resp.output_tokens == 14
    assert resp.ttft_ms == 18.5
    assert resp.total_latency_ms >= 0.0
    assert resp.model == "qwen-2.5-7b-instruct"
    assert resp.seed == 11


def test_openai_client_timings_fallback_and_env_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_val = "vllm-env-val-999"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("VLLM_API_KEY", env_val)
    seen_auth: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length > 0:
                self.rfile.read(content_length)
            seen_auth.append(self.headers.get("Authorization"))
            response_body = json.dumps(
                {
                    "choices": [{"message": {"content": "ok response"}}],
                    "timings": {"prompt_ms": 9.25},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response_body)))
            self.end_headers()
            self.wfile.write(response_body)

        def log_message(self, format: str, *args: object) -> None:
            return

    with _loopback_openai_server(Handler) as base_url:
        client = OpenAIInferenceClient(base_url=base_url)
        resp = client.complete(
            InferenceRequest(
                model="Qwen/Qwen2.5-7B-Instruct",
                system_prompt="System prompt text",
                user_prompt="User prompt text",
                seed=29,
            )
        )

    assert seen_auth == [f"Bearer {env_val}"]
    assert resp.ttft_ms == 9.25
    assert resp.input_tokens >= 1
    assert resp.output_tokens >= 1


def test_openai_client_redacts_secret_on_http_error_and_timeout(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_val = "sk-" + "inference-secret-42"

    class ErrorHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length > 0:
                self.rfile.read(content_length)
            body = f"upstream rejected Bearer {secret_val}".encode()
            self.send_response(502)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    caplog.set_level(logging.ERROR)
    with _loopback_openai_server(ErrorHandler) as base_url:
        client = OpenAIInferenceClient(base_url=base_url, api_key=secret_val, timeout_s=1.0)
        with pytest.raises(InferenceClientError) as exc_info:
            client.complete(
                InferenceRequest(
                    model="Qwen/Qwen2.5-7B-Instruct",
                    system_prompt="sys",
                    user_prompt="usr",
                    seed=11,
                )
            )

    assert exc_info.value.status_code == 502
    assert secret_val not in str(exc_info.value)
    assert secret_val not in caplog.text
    assert REDACTED in str(exc_info.value)
    assert REDACTED in caplog.text

    class SlowHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            time.sleep(0.35)
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    caplog.clear()
    with _loopback_openai_server(SlowHandler) as slow_url:
        slow_client = OpenAIInferenceClient(base_url=slow_url, api_key=secret_val, timeout_s=0.05)
        with pytest.raises(InferenceClientError, match="timed out") as timeout_exc:
            slow_client.complete(
                InferenceRequest(
                    model="Qwen/Qwen2.5-7B-Instruct",
                    system_prompt="sys",
                    user_prompt="usr",
                    seed=11,
                )
            )
    assert secret_val not in str(timeout_exc.value)
    assert secret_val not in caplog.text


def test_openai_client_rejects_bad_urls_malformed_json_and_bad_shapes() -> None:
    with pytest.raises(ValueError, match="scheme"):
        OpenAIInferenceClient(base_url="ftp://127.0.0.1:8000")
    with pytest.raises(ValueError, match="host"):
        OpenAIInferenceClient(base_url="http:///v1")
    with pytest.raises(ValueError, match="timeout_s"):
        OpenAIInferenceClient(base_url="http://127.0.0.1:8000", timeout_s=0.0)

    responses = [b"{not-json", b"[]", b'{"choices": []}', b'{"choices": [{"message": {}}]}']

    class BadPayloadHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            payload = responses.pop(0)
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    with _loopback_openai_server(BadPayloadHandler) as base_url:
        client = OpenAIInferenceClient(base_url=base_url)
        req = InferenceRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            system_prompt="sys",
            user_prompt="usr",
            seed=11,
        )
        for _ in range(4):
            with pytest.raises(InferenceClientError):
                client.complete(req)


def test_evaluate_response_and_arm1_deterministic_replay(tmp_path: Path) -> None:
    skills = [
        SkillDoc(
            name="github-pr",
            description="Manage GitHub pull requests.",
            body="Always run gh pr checks before merging.",
            plugin="ops-github",
            relative_path="ops-github/SKILL.md",
            content_sha256="a" * 64,
        ),
        SkillDoc(
            name="vercel-deploy",
            description="Inspect Vercel deployments.",
            body="Check vercel logs when build fails.",
            plugin="ops-vercel",
            relative_path="ops-vercel/SKILL.md",
            content_sha256="b" * 64,
        ),
    ]
    cases = [
        EvalCase(
            case_id="case-001",
            prompt="Open a pull request cleanly.",
            expected_skills=("github-pr",),
            expected_tools=("gh_pr_create",),
            checks=("gh pr checks",),
        ),
        EvalCase(
            case_id="case-002",
            prompt="Inspect deployment logs.",
            expected_skills=("vercel-deploy",),
            expected_tools=("vercel_logs",),
            reference_answer="vercel logs",
        ),
        EvalCase(
            case_id="case-003",
            prompt="Summarize workspace state.",
            expected_skills=(),
            expected_tools=(),
        ),
    ]
    tool_schemas: list[dict[str, object]] = [
        {"name": "gh_pr_create", "description": "Create PR"},
        {"name": "vercel_logs", "description": "Read deployment logs"},
    ]
    manifest = BenchmarkManifest(
        run_id="run-arm1-test",
        arm="full-prompt",
        model=ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision=VALID_SHA),
        seeds=(11, 29),
        corpus_hash="c" * 64,
    )

    def fake_handler(req: InferenceRequest) -> str:
        assert "github-pr" in req.system_prompt
        assert "vercel-deploy" in req.system_prompt
        assert "gh_pr_create" in req.system_prompt
        if "pull request" in req.user_prompt.lower():
            return "Run GH PR CHECKS first."
        if "deployment" in req.user_prompt.lower():
            return "Inspect VERCEL LOGS output."
        return "Workspace clean."

    transport = MockInferenceTransport(handler=fake_handler)
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    traces_a = run_arm1(
        manifest, skills, cases, transport, tool_schemas=tool_schemas, output_dir=dir_a
    )
    traces_b = run_arm1(
        manifest, skills, cases, transport, tool_schemas=tool_schemas, output_dir=dir_b
    )

    assert len(traces_a) == 6
    assert all(trace.passed for trace in traces_a)
    assert all(trace.arm == "full-prompt" for trace in traces_a)
    assert all(trace.routing is None for trace in traces_a)
    assert len({trace.system_prompt_sha256 for trace in traces_a}) == 1

    assert traces_b == traces_a
    json_a = (dir_a / "traces.json").read_text(encoding="utf-8")
    json_b = (dir_b / "traces.json").read_text(encoding="utf-8")
    assert json_a == json_b

    decoded = [RunTrace.from_dict(item) for item in json.loads(json_a)]
    assert decoded == traces_a

    assert evaluate_response(cases[2], "   ") is False


def test_arm1_rejects_unpinned_model_revision() -> None:
    manifest = BenchmarkManifest(
        run_id="bad-run",
        arm="full-prompt",
        model=ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision="main"),
        seeds=(11,),
        corpus_hash="d" * 64,
    )
    with pytest.raises(ValueError, match="40-character lowercase hex commit SHA"):
        run_arm1(manifest, (), (), MockInferenceTransport())


def test_openai_client_streaming_captures_real_ttft_and_usage() -> None:
    captured_body: dict[str, object] = {}

    class StreamHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            captured_body.update(json.loads(raw))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            time.sleep(0.03)
            chunk1 = json.dumps(
                {
                    "model": "qwen-stream",
                    "choices": [{"delta": {"content": "hello "}}],
                }
            )
            self.wfile.write(f"data: {chunk1}\n\n".encode())
            self.wfile.flush()

            time.sleep(0.05)
            chunk2 = json.dumps(
                {
                    "model": "qwen-stream",
                    "choices": [{"delta": {"content": "world"}}],
                    "usage": {"prompt_tokens": 88, "completion_tokens": 2},
                }
            )
            self.wfile.write(f"data: {chunk2}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, format: str, *args: object) -> None:
            return

    with _loopback_openai_server(StreamHandler) as base_url:
        client = OpenAIInferenceClient(base_url=base_url, stream=True, timeout_s=2.0)
        resp = client.complete(
            InferenceRequest(
                model="Qwen/Qwen2.5-7B-Instruct",
                system_prompt="sys",
                user_prompt="usr",
                seed=11,
            )
        )

    assert captured_body["stream"] is True
    assert captured_body["stream_options"] == {"include_usage": True}
    assert resp.text == "hello world"
    assert resp.model == "qwen-stream"
    assert resp.input_tokens == 88
    assert resp.output_tokens == 2
    assert resp.ttft_ms >= 20.0
    assert resp.total_latency_ms > resp.ttft_ms + 30.0
