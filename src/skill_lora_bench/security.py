"""Security helpers for model revision pinning and secret redaction."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

from skill_lora_bench.models import ModelRef

REDACTED = "[REDACTED]"

_HEX_SHA40_RE = re.compile(r"[0-9a-f]{40}")
_BEARER_TOKEN_RE = re.compile(r"(?i)\bBearer\s+\S+")
_PREFIX_TOKEN_RE = re.compile(r"\b(?:sk-[A-Za-z0-9._-]{3,}|hf_[A-Za-z0-9_-]{3,})")
_SENSITIVE_HEADER_NAMES = frozenset({"authorization", "x-api-key", "proxy-authorization"})
_SENSITIVE_HEADER_SUBSTRINGS = ("token", "secret", "key", "password")


def assert_pinned_revision(
    model_id: str,
    revision: str,
    *,
    is_local: bool = False,
) -> str:
    """Ensure model references are pinned to an immutable revision."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    if not isinstance(revision, str):
        raise ValueError(f"Model {model_id!r} revision must be a string")

    if is_local:
        stripped = revision.strip()
        if not stripped:
            raise ValueError(
                f"Local model {model_id!r} requires a non-empty revision or local digest"
            )
        return stripped

    if _HEX_SHA40_RE.fullmatch(revision) is None:
        raise ValueError(
            f"Remote model {model_id!r} must be pinned to a 40-character lowercase "
            f"hex commit SHA, got {revision!r}"
        )
    return revision


def validate_model_ref(ref: ModelRef) -> ModelRef:
    """Validate a ModelRef's model identifier, pinned revision, and adapter identifier."""
    assert_pinned_revision(ref.model_id, ref.revision, is_local=ref.is_local)
    if ref.adapter_id is not None and not ref.adapter_id.strip():
        raise ValueError("adapter_id must not be empty when provided")
    return ref


def redact_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of HTTP headers with sensitive values replaced by [REDACTED]."""
    redacted: dict[str, str] = {}
    for name, value in headers.items():
        lowered = name.lower()
        is_sensitive = lowered in _SENSITIVE_HEADER_NAMES or any(
            marker in lowered for marker in _SENSITIVE_HEADER_SUBSTRINGS
        )
        redacted[name] = REDACTED if is_sensitive else value
    return redacted


def redact_text(text: str, secrets: Iterable[str] = ()) -> str:
    """Mask explicit secrets, Bearer tokens, and sk-/hf_ token patterns in text."""
    result = text
    unique_secrets = sorted(
        {secret for secret in secrets if secret},
        key=len,
        reverse=True,
    )
    for secret in unique_secrets:
        result = result.replace(secret, REDACTED)
    result = _BEARER_TOKEN_RE.sub(f"Bearer {REDACTED}", result)
    result = _PREFIX_TOKEN_RE.sub(REDACTED, result)
    return result
