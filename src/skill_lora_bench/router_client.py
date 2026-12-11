"""MoE decision router HTTP client and deterministic in-memory mock router."""

from __future__ import annotations

import http.client
import json
import logging
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

from skill_lora_bench.models import SkillDoc
from skill_lora_bench.security import redact_headers, redact_text

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class RouteRequest:
    """Request payload sent to ``litemcp serve`` ``POST /route``."""

    query: str
    top_k_experts: int = 3
    top_k_tools: int = 12
    threshold: float = 0.25
    include_write: bool = False
    include_privileged: bool = False
    active_experts: tuple[str, ...] = ()

    def to_payload(self) -> dict[str, object]:
        """Serialize into the camelCase JSON payload expected by ``litemcp /route``."""
        return {
            "query": self.query,
            "topKExperts": self.top_k_experts,
            "topKTools": self.top_k_tools,
            "threshold": self.threshold,
            "includeWrite": self.include_write,
            "includePrivileged": self.include_privileged,
            "activeExperts": list(self.active_experts),
        }


@dataclass(frozen=True)
class RouteResponse:
    """Activated experts, tools, schemas, and policy telemetry returned by the router."""

    activated_experts: tuple[str, ...]
    activated_tools: tuple[str, ...]
    tool_schemas: tuple[dict[str, object], ...]
    latency_ms: float
    requires_write: bool = False
    provider: str = "lexical"


class RouterClientError(RuntimeError):
    """Raised when a router call fails authentication, transport, or response validation."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


class RouterTransport(Protocol):
    """Protocol implemented by live and mock MoE decision routers."""

    def route(self, request: RouteRequest) -> RouteResponse:
        """Route a query to activated skills/experts and lazy-loaded tool schemas."""
        ...


def _validate_router_url(base_url: str) -> tuple[str, str, int | None, str]:
    parsed = urlsplit(base_url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"base_url scheme must be 'http' or 'https', got {parsed.scheme!r}")
    if not parsed.hostname:
        raise ValueError("base_url must include a host")
    return parsed.scheme, parsed.hostname, parsed.port, parsed.path.rstrip("/")


class RouterClient:
    """HTTP client for ``litemcp serve`` ``POST /route`` with Bearer auth and redaction."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:47821",
        token: str | None = None,
        token_file: Path | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._scheme, self._host, self._port, self._base_path = _validate_router_url(base_url)
        self._timeout_s = timeout_s
        self._token = self._resolve_token(token, token_file)

    @staticmethod
    def _resolve_token(explicit_token: str | None, token_file: Path | None) -> str | None:
        if explicit_token is not None and explicit_token.strip():
            return explicit_token.strip()

        for env_name in (
            "LITEMCP_ROUTER_API_KEY",
            "OPS_MCP_TOKEN",
            "LITEMCP_ROUTER_TOKEN",
        ):
            env_value = os.environ.get(env_name, "").strip()
            if env_value:
                return env_value

        candidate = token_file if token_file is not None else (Path.home() / ".ops" / "serve.token")
        if candidate.is_file():
            file_token = candidate.read_text(encoding="utf-8").strip()
            if file_token:
                return file_token
        return None

    def _secrets(self) -> tuple[str, ...]:
        return (self._token,) if self._token else ()

    def _open_connection(self) -> http.client.HTTPConnection:
        if self._scheme == "https":
            return http.client.HTTPSConnection(
                self._host,
                port=self._port,
                timeout=self._timeout_s,
            )
        return http.client.HTTPConnection(
            self._host,
            port=self._port,
            timeout=self._timeout_s,
        )

    def route(self, request: RouteRequest) -> RouteResponse:
        """Send a routing query to ``POST /route`` and parse the decision response."""
        endpoint = f"{self._base_path}/route"
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self._token is not None:
            headers["Authorization"] = f"Bearer {self._token}"

        payload = json.dumps(request.to_payload()).encode("utf-8")
        secrets = self._secrets()
        start = time.perf_counter()
        conn = self._open_connection()
        try:
            conn.request("POST", endpoint, body=payload, headers=headers)
            response = conn.getresponse()
            raw_body = response.read()
            status = response.status
        except TimeoutError as exc:
            message = redact_text(
                f"Router request timed out after {self._timeout_s:.2f}s: {exc}",
                secrets=secrets,
            )
            logger.error("%s headers=%s", message, redact_headers(headers))
            raise RouterClientError(message) from exc
        except (OSError, http.client.HTTPException) as exc:
            message = redact_text(f"Router transport error: {exc}", secrets=secrets)
            logger.error("%s headers=%s", message, redact_headers(headers))
            raise RouterClientError(message) from exc
        finally:
            conn.close()

        measured_latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
        decoded_body = raw_body.decode("utf-8", errors="replace")

        if status == 401:
            safe_headers = redact_headers(headers)
            message = redact_text(
                "Router authentication failed (HTTP 401 Unauthorized)",
                secrets=secrets,
            )
            logger.error("Router unauthorized status=401 headers=%s", safe_headers)
            raise RouterClientError(message, status_code=401)

        if status != 200:
            safe_body = redact_text(decoded_body[:512], secrets=secrets)
            safe_headers = redact_headers(headers)
            message = redact_text(
                f"Router returned HTTP {status}: {safe_body}",
                secrets=secrets,
            )
            logger.error(
                "Router HTTP failure status=%s headers=%s body=%s",
                status,
                safe_headers,
                safe_body,
            )
            raise RouterClientError(message, status_code=status)

        try:
            parsed = json.loads(decoded_body)
        except json.JSONDecodeError as exc:
            message = redact_text(
                f"Router returned malformed JSON: {exc.msg}",
                secrets=secrets,
            )
            logger.error("%s", message)
            raise RouterClientError(message, status_code=status) from exc

        return _parse_route_response(parsed, measured_latency_ms)


def _extract_names(raw: object, field: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise RouterClientError(f"Router response field {field!r} must be a list", status_code=200)
    names: list[str] = []
    for item in raw:
        if isinstance(item, str):
            if item.strip():
                names.append(item.strip())
        elif isinstance(item, Mapping):
            candidate = item.get("name") or item.get("expert") or item.get("id")
            if isinstance(candidate, str) and candidate.strip():
                names.append(candidate.strip())
            else:
                raise RouterClientError(
                    f"Router response field {field!r} contains object without name",
                    status_code=200,
                )
        else:
            raise RouterClientError(
                f"Router response field {field!r} items must be strings or objects",
                status_code=200,
            )
    return tuple(names)


def _extract_tool_schemas(raw: object) -> tuple[dict[str, object], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise RouterClientError(
            "Router response field 'toolSchemas' must be a list", status_code=200
        )
    schemas: list[dict[str, object]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise RouterClientError(
                "Router response field 'toolSchemas' items must be objects",
                status_code=200,
            )
        schemas.append({str(k): v for k, v in item.items()})
    return tuple(schemas)


def _parse_route_response(parsed: object, measured_latency_ms: float) -> RouteResponse:
    if not isinstance(parsed, Mapping):
        raise RouterClientError("Router response JSON must be an object", status_code=200)

    raw_experts = parsed.get("activatedExperts", parsed.get("activated_experts"))
    raw_tools = parsed.get("activatedTools", parsed.get("activated_tools"))
    raw_schemas = parsed.get("toolSchemas", parsed.get("tool_schemas"))
    raw_latency = parsed.get("latencyMs", parsed.get("latency_ms"))
    raw_requires_write = parsed.get("requiresWrite", parsed.get("requires_write", False))
    raw_provider = parsed.get("provider", "lexical")

    latency_ms = (
        float(raw_latency)
        if isinstance(raw_latency, int | float)
        and not isinstance(raw_latency, bool)
        and raw_latency >= 0
        else round(measured_latency_ms, 3)
    )
    requires_write = bool(raw_requires_write) if isinstance(raw_requires_write, bool) else False
    provider = raw_provider if isinstance(raw_provider, str) and raw_provider.strip() else "lexical"

    return RouteResponse(
        activated_experts=_extract_names(raw_experts, "activatedExperts"),
        activated_tools=_extract_names(raw_tools, "activatedTools"),
        tool_schemas=_extract_tool_schemas(raw_schemas),
        latency_ms=latency_ms,
        requires_write=requires_write,
        provider=provider,
    )


@dataclass(frozen=True)
class MockExpert:
    """Expert entry registered with ``MockRouterClient``."""

    skill_name: str
    description: str
    tools: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    requires_write: bool = False
    requires_privileged: bool = False
    tool_schemas: tuple[dict[str, object], ...] = ()


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _schema_name(schema: Mapping[str, object]) -> str | None:
    direct = schema.get("name")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    fn = schema.get("function")
    if isinstance(fn, Mapping):
        nested = fn.get("name")
        if isinstance(nested, str) and nested.strip():
            return nested.strip()
    return None


class MockRouterClient:
    """Deterministic lexical MoE router for CPU CI and unit testing."""

    def __init__(
        self,
        experts: Sequence[MockExpert | tuple[str, str, Sequence[str]]] = (),
        *,
        provider: str = "mock-lexical",
        latency_ms: float = 1.5,
    ) -> None:
        normalized: list[MockExpert] = []
        for entry in experts:
            if isinstance(entry, MockExpert):
                normalized.append(entry)
            else:
                skill_name, description, tools = entry
                normalized.append(
                    MockExpert(
                        skill_name=skill_name,
                        description=description,
                        tools=tuple(tools),
                    )
                )
        self._experts = tuple(normalized)
        self._provider = provider
        self._latency_ms = latency_ms

    @classmethod
    def from_skills(
        cls,
        skills: Sequence[SkillDoc],
        tool_map: Mapping[str, Sequence[str]] | None = None,
        tool_schemas: Sequence[dict[str, object]] = (),
        *,
        provider: str = "mock-lexical",
        latency_ms: float = 1.5,
    ) -> MockRouterClient:
        """Build a ``MockRouterClient`` directly from ``SkillDoc`` entries."""
        schemas_by_name: dict[str, dict[str, object]] = {}
        for schema in tool_schemas:
            name = _schema_name(schema)
            if name is not None:
                schemas_by_name[name] = dict(schema)

        experts: list[MockExpert] = []
        for skill in skills:
            tools = tuple(tool_map.get(skill.name, ())) if tool_map is not None else ()
            matched_schemas = tuple(
                schemas_by_name[tool] for tool in tools if tool in schemas_by_name
            )
            experts.append(
                MockExpert(
                    skill_name=skill.name,
                    description=f"{skill.description} {skill.body[:200]}",
                    tools=tools,
                    tags=skill.tags,
                    tool_schemas=matched_schemas,
                )
            )
        return cls(experts, provider=provider, latency_ms=latency_ms)

    def route(self, request: RouteRequest) -> RouteResponse:
        """Score query tokens against registered experts and return top-k activations."""
        query_tokens = _tokenize(request.query)
        active_set = set(request.active_experts)
        scored: list[tuple[float, MockExpert]] = []

        for expert in self._experts:
            if expert.requires_write and not request.include_write:
                continue
            if expert.requires_privileged and not request.include_privileged:
                continue

            expert_tokens = (
                _tokenize(expert.skill_name)
                | _tokenize(expert.description)
                | _tokenize(" ".join(expert.tools))
                | _tokenize(" ".join(expert.tags))
            )
            if expert.skill_name in active_set:
                score = 1.0
            elif not query_tokens or not expert_tokens:
                score = 0.0
            else:
                overlap = len(query_tokens & expert_tokens)
                score = overlap / len(query_tokens)

            if score >= request.threshold:
                scored.append((score, expert))

        scored.sort(key=lambda item: (-item[0], item[1].skill_name))
        selected = [expert for _, expert in scored[: request.top_k_experts]]

        activated_experts = tuple(expert.skill_name for expert in selected)
        tools: list[str] = []
        schemas: list[dict[str, object]] = []
        seen_tools: set[str] = set()
        seen_schema_names: set[str] = set()
        requires_write = False

        for expert in selected:
            if expert.requires_write:
                requires_write = True
            for tool in expert.tools:
                if tool not in seen_tools and len(tools) < request.top_k_tools:
                    seen_tools.add(tool)
                    tools.append(tool)
            for schema in expert.tool_schemas:
                name = _schema_name(schema)
                if name is not None and name in seen_schema_names:
                    continue
                if len(schemas) >= request.top_k_tools:
                    break
                if name is not None:
                    seen_schema_names.add(name)
                schemas.append(dict(schema))

        return RouteResponse(
            activated_experts=activated_experts,
            activated_tools=tuple(tools),
            tool_schemas=tuple(schemas),
            latency_ms=self._latency_ms,
            requires_write=requires_write,
            provider=self._provider,
        )
