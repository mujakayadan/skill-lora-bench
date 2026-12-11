"""Unit tests for RouterClient, MockRouterClient, and secret redaction."""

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

from skill_lora_bench.models import SkillDoc
from skill_lora_bench.router_client import (
    MockExpert,
    MockRouterClient,
    RouterClient,
    RouterClientError,
    RouteRequest,
)
from skill_lora_bench.security import REDACTED


@contextmanager
def _loopback_router_server(
    handler_cls: type[BaseHTTPRequestHandler],
) -> Generator[str]:
    server = HTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_router_client_200_parses_camel_case_payload_and_response() -> None:
    captured: dict[str, object] = {}
    auth_val = "router-bearer-val-111"

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            captured["path"] = self.path
            captured["auth"] = self.headers.get("Authorization")
            captured["payload"] = json.loads(raw)
            body = json.dumps(
                {
                    "activatedExperts": [{"name": "github-pr"}, "vercel-deploy"],
                    "activatedTools": ["gh_pr_create", {"name": "vercel_logs"}],
                    "toolSchemas": [{"name": "gh_pr_create", "description": "Create PR"}],
                    "latencyMs": 4.2,
                    "requiresWrite": True,
                    "provider": "clef",
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    with _loopback_router_server(Handler) as base_url:
        client = RouterClient(base_url=base_url, token=auth_val, timeout_s=2.0)
        resp = client.route(
            RouteRequest(
                query="open a pull request and check vercel logs",
                top_k_experts=2,
                top_k_tools=6,
                threshold=0.3,
                include_write=True,
                include_privileged=False,
                active_experts=("github-pr",),
            )
        )

    assert captured["path"] == "/route"
    assert captured["auth"] == f"Bearer {auth_val}"
    assert captured["payload"] == {
        "query": "open a pull request and check vercel logs",
        "topKExperts": 2,
        "topKTools": 6,
        "threshold": 0.3,
        "includeWrite": True,
        "includePrivileged": False,
        "activeExperts": ["github-pr"],
    }
    assert resp.activated_experts == ("github-pr", "vercel-deploy")
    assert resp.activated_tools == ("gh_pr_create", "vercel_logs")
    assert resp.tool_schemas == ({"name": "gh_pr_create", "description": "Create PR"},)
    assert resp.latency_ms == 4.2
    assert resp.requires_write is True
    assert resp.provider == "clef"


def test_router_client_401_and_500_redact_secret_in_exceptions_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    redacted_val = "ops-sentinel-loopback-987"

    class UnauthorizedHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.dumps({"error": f"bad token {redacted_val}"}).encode("utf-8")
            self.send_response(401)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    caplog.set_level(logging.ERROR)
    with _loopback_router_server(UnauthorizedHandler) as base_url:
        client = RouterClient(base_url=base_url, token=redacted_val)
        with pytest.raises(RouterClientError) as exc_401:
            client.route(RouteRequest(query="status"))

    assert exc_401.value.status_code == 401
    assert redacted_val not in str(exc_401.value)
    assert redacted_val not in caplog.text
    assert REDACTED in caplog.text

    class ServerErrorHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = f"failed with Bearer {redacted_val}".encode()
            self.send_response(500)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    caplog.clear()
    with _loopback_router_server(ServerErrorHandler) as base_url:
        client = RouterClient(base_url=base_url, token=redacted_val)
        with pytest.raises(RouterClientError) as exc_500:
            client.route(RouteRequest(query="status"))

    assert exc_500.value.status_code == 500
    assert redacted_val not in str(exc_500.value)
    assert redacted_val not in caplog.text
    assert REDACTED in str(exc_500.value)


def test_router_client_timeout_and_malformed_json_and_bad_shapes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    redacted_val = "router-timeout-val-777"

    class SlowHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            time.sleep(0.35)
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    caplog.set_level(logging.ERROR)
    with _loopback_router_server(SlowHandler) as slow_url:
        client = RouterClient(base_url=slow_url, token=redacted_val, timeout_s=0.05)
        with pytest.raises(RouterClientError, match="timed out") as timeout_exc:
            client.route(RouteRequest(query="status"))

    assert redacted_val not in str(timeout_exc.value)
    assert redacted_val not in caplog.text

    bad_payloads = [
        b"{bad-json",
        b"[]",
        b'{"activatedExperts": "not-a-list"}',
        b'{"activatedExperts": [{}]}',
        b'{"activatedExperts": [123]}',
        b'{"toolSchemas": "bad"}',
        b'{"toolSchemas": [42]}',
    ]

    class BadJsonHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = bad_payloads.pop(0)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    with _loopback_router_server(BadJsonHandler) as bad_url:
        client = RouterClient(base_url=bad_url, token=redacted_val)
        for _ in range(7):
            with pytest.raises(RouterClientError):
                client.route(RouteRequest(query="status"))


def test_router_client_token_resolution_and_url_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="scheme"):
        RouterClient(base_url="file:///tmp/route")
    with pytest.raises(ValueError, match="host"):
        RouterClient(base_url="http:///route")
    with pytest.raises(ValueError, match="timeout_s"):
        RouterClient(timeout_s=-1.0)

    monkeypatch.delenv("LITEMCP_ROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPS_MCP_TOKEN", raising=False)
    monkeypatch.delenv("LITEMCP_ROUTER_TOKEN", raising=False)

    token_file = tmp_path / "serve.token"
    file_val = "file-val-1"
    token_file.write_text(f"  {file_val}\n", encoding="utf-8")

    client_from_file = RouterClient(token_file=token_file)
    assert client_from_file._secrets() == (file_val,)

    env_val = "env-val-2"
    monkeypatch.setenv("OPS_MCP_TOKEN", env_val)
    client_from_env = RouterClient(token_file=token_file)
    assert client_from_env._secrets() == (env_val,)


def test_mock_router_client_scoring_gating_and_from_skills() -> None:
    skills = [
        SkillDoc(
            name="github-pr",
            description="Create and inspect GitHub pull requests.",
            body="Use gh pr create or gh pr view.",
            plugin="ops-github",
            relative_path="ops-github/SKILL.md",
            content_sha256="a" * 64,
            tags=("git", "pr"),
        ),
        SkillDoc(
            name="vercel-deploy",
            description="Check Vercel deployments and build logs.",
            body="Use vercel logs for build errors.",
            plugin="ops-vercel",
            relative_path="ops-vercel/SKILL.md",
            content_sha256="b" * 64,
            tags=("deploy",),
        ),
        SkillDoc(
            name="stripe-billing",
            description="Query Stripe invoices and customers.",
            body="Use stripe invoices list.",
            plugin="ops-stripe",
            relative_path="ops-stripe/SKILL.md",
            content_sha256="c" * 64,
        ),
    ]
    tool_schemas: list[dict[str, object]] = [
        {"name": "gh_pr_view", "description": "View PR"},
        {"function": {"name": "vercel_logs", "description": "Read logs"}},
        {"name": "stripe_invoices", "description": "List invoices"},
    ]
    router = MockRouterClient.from_skills(
        skills,
        tool_map={
            "github-pr": ["gh_pr_view"],
            "vercel-deploy": ["vercel_logs"],
            "stripe-billing": ["stripe_invoices"],
        },
        tool_schemas=tool_schemas,
    )
    resp = router.route(
        RouteRequest(query="inspect github pull requests", top_k_experts=1, threshold=0.2)
    )
    assert resp.activated_experts == ("github-pr",)
    assert resp.activated_tools == ("gh_pr_view",)
    assert len(resp.tool_schemas) == 1

    gated_router = MockRouterClient(
        experts=[
            MockExpert(
                skill_name="github-write",
                description="Merge pull request",
                tools=("gh_pr_merge",),
                requires_write=True,
            ),
            ("github-read", "View pull request", ["gh_pr_view"]),
        ]
    )
    read_only = gated_router.route(
        RouteRequest(query="pull request", threshold=0.2, include_write=False)
    )
    assert read_only.activated_experts == ("github-read",)

    with_write = gated_router.route(
        RouteRequest(
            query="pull request",
            threshold=0.2,
            include_write=True,
            active_experts=("github-write",),
        )
    )
    assert "github-write" in with_write.activated_experts
    assert with_write.requires_write is True
