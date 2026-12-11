"""OpenAI-compatible inference client and deterministic mock transport."""

from __future__ import annotations

import http.client
import json
import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit

from skill_lora_bench.security import redact_headers, redact_text

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InferenceRequest:
    """Single completion request sent to an OpenAI-compatible inference server."""

    model: str
    system_prompt: str
    user_prompt: str
    seed: int
    temperature: float = 0.0
    max_tokens: int = 1024


@dataclass(frozen=True)
class InferenceResponse:
    """Normalized completion output and token/latency telemetry."""

    text: str
    input_tokens: int
    output_tokens: int
    ttft_ms: float
    total_latency_ms: float
    model: str
    seed: int


class InferenceClientError(RuntimeError):
    """Raised when an inference request fails or returns an invalid payload."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


class InferenceTransport(Protocol):
    """Protocol implemented by live and mock inference transports."""

    def complete(self, request: InferenceRequest) -> InferenceResponse:
        """Execute a single completion request and return normalized telemetry."""
        ...


def _estimate_tokens(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, len(stripped) // 4)


def _validate_http_url(base_url: str) -> tuple[str, str, int | None, str]:
    parsed = urlsplit(base_url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"base_url scheme must be 'http' or 'https', got {parsed.scheme!r}")
    if not parsed.hostname:
        raise ValueError("base_url must include a host")
    return parsed.scheme, parsed.hostname, parsed.port, parsed.path.rstrip("/")


class OpenAIInferenceClient:
    """HTTP client for OpenAI-compatible ``POST /v1/chat/completions`` endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        api_key: str | None = None,
        timeout_s: float = 30.0,
        *,
        stream: bool = False,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._scheme, self._host, self._port, self._base_path = _validate_http_url(base_url)
        self._timeout_s = timeout_s
        self._api_key = self._resolve_api_key(api_key)
        self._stream = stream

    @staticmethod
    def _resolve_api_key(explicit_key: str | None) -> str | None:
        if explicit_key is not None and explicit_key.strip():
            return explicit_key.strip()
        for env_name in ("OPENAI_API_KEY", "VLLM_API_KEY"):
            env_value = os.environ.get(env_name, "").strip()
            if env_value:
                return env_value
        return None

    def _secrets(self) -> tuple[str, ...]:
        return (self._api_key,) if self._api_key else ()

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

    def complete(self, request: InferenceRequest) -> InferenceResponse:
        """Send a chat completion request to ``/v1/chat/completions``."""
        endpoint = f"{self._base_path}/v1/chat/completions"
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if self._stream else "application/json",
        }
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key}"

        body_obj: dict[str, object] = {
            "model": request.model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "seed": request.seed,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if self._stream:
            body_obj["stream"] = True
            body_obj["stream_options"] = {"include_usage": True}
        payload = json.dumps(body_obj).encode("utf-8")

        secrets = self._secrets()
        start = time.perf_counter()
        conn = self._open_connection()
        try:
            conn.request("POST", endpoint, body=payload, headers=headers)
            response = conn.getresponse()
            status = response.status
            if status != 200:
                raw_err = response.read().decode("utf-8", errors="replace")
                safe_body = redact_text(raw_err[:512], secrets=secrets)
                safe_headers = redact_headers(headers)
                message = redact_text(
                    f"Inference server returned HTTP {status}: {safe_body}",
                    secrets=secrets,
                )
                logger.error(
                    "Inference HTTP failure status=%s headers=%s body=%s",
                    status,
                    safe_headers,
                    safe_body,
                )
                raise InferenceClientError(message, status_code=status)

            if self._stream:
                return _read_openai_sse_stream(
                    response=response,
                    request=request,
                    start=start,
                    secrets=secrets,
                )
            raw_body = response.read()
        except TimeoutError as exc:
            message = redact_text(
                f"Inference request timed out after {self._timeout_s:.2f}s: {exc}",
                secrets=secrets,
            )
            logger.error("%s headers=%s", message, redact_headers(headers))
            raise InferenceClientError(message) from exc
        except (OSError, http.client.HTTPException) as exc:
            message = redact_text(f"Inference transport error: {exc}", secrets=secrets)
            logger.error("%s headers=%s", message, redact_headers(headers))
            raise InferenceClientError(message) from exc
        finally:
            conn.close()

        total_latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
        decoded_body = raw_body.decode("utf-8", errors="replace")

        try:
            parsed = json.loads(decoded_body)
        except json.JSONDecodeError as exc:
            message = redact_text(
                f"Inference server returned malformed JSON: {exc.msg}",
                secrets=secrets,
            )
            logger.error("%s", message)
            raise InferenceClientError(message, status_code=status) from exc

        return _parse_openai_response(
            parsed=parsed,
            request=request,
            total_latency_ms=total_latency_ms,
            secrets=secrets,
        )


def _read_openai_sse_stream(
    *,
    response: http.client.HTTPResponse,
    request: InferenceRequest,
    start: float,
    secrets: tuple[str, ...],
) -> InferenceResponse:
    chunks: list[str] = []
    ttft_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    resolved_model = request.model

    while True:
        raw_line = response.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        data_part = line[5:].strip()
        if data_part == "[DONE]":
            break
        try:
            parsed = json.loads(data_part)
        except json.JSONDecodeError as exc:
            message = redact_text(
                f"Inference SSE stream returned malformed JSON: {exc.msg}",
                secrets=secrets,
            )
            logger.error("%s", message)
            raise InferenceClientError(message, status_code=200) from exc
        if not isinstance(parsed, Mapping):
            continue

        model_val = parsed.get("model")
        if isinstance(model_val, str) and model_val.strip():
            resolved_model = model_val

        raw_usage = parsed.get("usage")
        if isinstance(raw_usage, Mapping):
            raw_in = raw_usage.get("prompt_tokens")
            if isinstance(raw_in, int) and not isinstance(raw_in, bool) and raw_in >= 0:
                prompt_tokens = raw_in
            raw_out = raw_usage.get("completion_tokens")
            if isinstance(raw_out, int) and not isinstance(raw_out, bool) and raw_out >= 0:
                completion_tokens = raw_out

        choices = parsed.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            continue
        delta = choices[0].get("delta")
        if not isinstance(delta, Mapping):
            continue
        content = delta.get("content")
        if isinstance(content, str) and content:
            if ttft_ms is None:
                ttft_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            chunks.append(content)

    total_latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
    text = "".join(chunks)
    if secrets:
        text = redact_text(text, secrets=secrets)
    resolved_in = (
        prompt_tokens
        if prompt_tokens is not None
        else max(1, _estimate_tokens(f"{request.system_prompt}\n{request.user_prompt}"))
    )
    resolved_out = completion_tokens if completion_tokens is not None else _estimate_tokens(text)
    resolved_ttft = ttft_ms if ttft_ms is not None else total_latency_ms
    return InferenceResponse(
        text=text,
        input_tokens=resolved_in,
        output_tokens=resolved_out,
        ttft_ms=round(resolved_ttft, 3),
        total_latency_ms=round(total_latency_ms, 3),
        model=resolved_model,
        seed=request.seed,
    )


def _extract_ttft_ms(
    parsed: Mapping[str, object],
    usage: Mapping[str, object],
    total_latency_ms: float,
) -> float:
    for container, key in (
        (parsed, "ttft_ms"),
        (usage, "ttft_ms"),
    ):
        raw = container.get(key)
        if isinstance(raw, int | float) and not isinstance(raw, bool) and raw >= 0:
            return float(raw)

    timings = parsed.get("timings")
    if isinstance(timings, Mapping):
        prompt_ms = timings.get("prompt_ms")
        if (
            isinstance(prompt_ms, int | float)
            and not isinstance(prompt_ms, bool)
            and prompt_ms >= 0
        ):
            return float(prompt_ms)

    return round(total_latency_ms * 0.25, 3)


def _parse_openai_response(
    *,
    parsed: object,
    request: InferenceRequest,
    total_latency_ms: float,
    secrets: tuple[str, ...],
) -> InferenceResponse:
    if not isinstance(parsed, Mapping):
        message = "Inference response JSON must be an object"
        logger.error("%s", message)
        raise InferenceClientError(message, status_code=200)

    choices = parsed.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        message = "Inference response missing choices[0]"
        logger.error("%s", message)
        raise InferenceClientError(message, status_code=200)

    first_choice = choices[0]
    message_obj = first_choice.get("message")
    if not isinstance(message_obj, Mapping) or not isinstance(message_obj.get("content"), str):
        message = "Inference response missing choices[0].message.content string"
        logger.error("%s", message)
        raise InferenceClientError(message, status_code=200)

    text = message_obj["content"]
    raw_usage = parsed.get("usage")
    usage: Mapping[str, object] = raw_usage if isinstance(raw_usage, Mapping) else {}

    prompt_tokens = usage.get("prompt_tokens")
    if (
        isinstance(prompt_tokens, int)
        and not isinstance(prompt_tokens, bool)
        and prompt_tokens >= 0
    ):
        input_tokens = prompt_tokens
    else:
        input_tokens = max(1, _estimate_tokens(f"{request.system_prompt}\n{request.user_prompt}"))

    completion_tokens = usage.get("completion_tokens")
    if (
        isinstance(completion_tokens, int)
        and not isinstance(completion_tokens, bool)
        and completion_tokens >= 0
    ):
        output_tokens = completion_tokens
    else:
        output_tokens = _estimate_tokens(text)

    ttft_ms = _extract_ttft_ms(parsed, usage, total_latency_ms)
    model_name = parsed.get("model")
    resolved_model = (
        model_name if isinstance(model_name, str) and model_name.strip() else request.model
    )

    if secrets:
        text = redact_text(text, secrets=secrets)

    return InferenceResponse(
        text=text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        ttft_ms=ttft_ms,
        total_latency_ms=round(total_latency_ms, 3),
        model=resolved_model,
        seed=request.seed,
    )


class MockInferenceTransport:
    """Deterministic in-memory inference transport for CPU CI and unit tests."""

    def __init__(
        self,
        handler: Callable[[InferenceRequest], str] | None = None,
        *,
        base_ttft_ms: float = 5.0,
        ms_per_input_token: float = 0.05,
        ms_per_output_token: float = 0.5,
    ) -> None:
        self._handler = handler
        self._base_ttft_ms = base_ttft_ms
        self._ms_per_input_token = ms_per_input_token
        self._ms_per_output_token = ms_per_output_token

    def complete(self, request: InferenceRequest) -> InferenceResponse:
        """Compute a deterministic completion and token/latency telemetry."""
        text = (
            self._handler(request)
            if self._handler is not None
            else f"[model={request.model} seed={request.seed}] {request.user_prompt}"
        )
        combined_input = f"{request.system_prompt}\n{request.user_prompt}".strip()
        input_tokens = max(1, len(combined_input) // 4)
        output_tokens = max(1, len(text.strip()) // 4)
        ttft_ms = round(self._base_ttft_ms + input_tokens * self._ms_per_input_token, 3)
        total_latency_ms = round(ttft_ms + output_tokens * self._ms_per_output_token, 3)
        return InferenceResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            ttft_ms=ttft_ms,
            total_latency_ms=total_latency_ms,
            model=request.model,
            seed=request.seed,
        )
