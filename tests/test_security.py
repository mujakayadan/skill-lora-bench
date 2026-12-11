"""Unit tests for model revision pinning and secret redaction."""

from __future__ import annotations

from typing import Any

import pytest

from skill_lora_bench.models import ModelRef
from skill_lora_bench.security import (
    REDACTED,
    assert_pinned_revision,
    redact_headers,
    redact_text,
    validate_model_ref,
)

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


def test_assert_pinned_revision_accepts_valid_sha_and_local_refs() -> None:
    assert assert_pinned_revision("Qwen/Qwen2.5-7B-Instruct", VALID_SHA) == VALID_SHA
    assert (
        assert_pinned_revision("local/qwen-7b", "sha256:local-digest-1", is_local=True)
        == "sha256:local-digest-1"
    )

    pinned_ref = ModelRef(model_id="Qwen/Qwen2.5-7B-Instruct", revision=VALID_SHA)
    assert validate_model_ref(pinned_ref) == pinned_ref

    local_ref = ModelRef(
        model_id="local/qwen-7b",
        revision="local-v1",
        is_local=True,
        adapter_id="adapter-sha",
    )
    assert validate_model_ref(local_ref) == local_ref


@pytest.mark.parametrize(
    "bad_revision",
    [
        "",
        "   ",
        "main",
        "master",
        "latest",
        "v1.0.0",
        "feat/test-branch",
        "0123456789abcdef",
        "0123456789ABCDEF0123456789ABCDEF01234567",
        f"{VALID_SHA}a",
        f"{VALID_SHA}\n",
    ],
)
def test_assert_pinned_revision_rejects_unpinned_remote_refs(bad_revision: str) -> None:
    with pytest.raises(ValueError, match="40-character lowercase hex commit SHA"):
        assert_pinned_revision("Qwen/Qwen2.5-7B-Instruct", bad_revision)


def test_assert_pinned_revision_validates_model_id_and_local_revision() -> None:
    with pytest.raises(ValueError, match="model_id"):
        assert_pinned_revision("", VALID_SHA)

    non_str_rev: Any = 123
    with pytest.raises(ValueError, match="must be a string"):
        assert_pinned_revision("Qwen/Qwen2.5-7B-Instruct", non_str_rev)

    with pytest.raises(ValueError, match="non-empty revision"):
        assert_pinned_revision("local/qwen", "   ", is_local=True)

    with pytest.raises(ValueError, match="adapter_id"):
        validate_model_ref(
            ModelRef(
                model_id="local/qwen",
                revision="local-v1",
                is_local=True,
                adapter_id="   ",
            )
        )


def test_redact_headers_masks_sensitive_keys() -> None:
    headers = {
        "Authorization": f"Bearer {'example-auth-value'}",
        "X-API-Key": "example-api-value",
        "Proxy-Authorization": "Basic ZHVtbXk=",
        "X-Session-Token": "tok-123",
        "X-Client-Secret": "sec-456",
        "X-User-Password": "pw-789",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    sanitized = redact_headers(headers)

    assert sanitized["Authorization"] == REDACTED
    assert sanitized["X-API-Key"] == REDACTED
    assert sanitized["Proxy-Authorization"] == REDACTED
    assert sanitized["X-Session-Token"] == REDACTED
    assert sanitized["X-Client-Secret"] == REDACTED
    assert sanitized["X-User-Password"] == REDACTED
    assert sanitized["Content-Type"] == "application/json"
    assert sanitized["Accept"] == "application/json"


def test_redact_text_masks_explicit_secrets_bearer_and_prefixed_tokens() -> None:
    explicit_val = "custom-loopback-value-999"
    bearer_val = "opaque-bearer-999"
    openai_like = "sk-" + "example987654"
    hf_like = "hf_" + "example123456"
    raw_log = (
        f"Header Authorization: Bearer {bearer_val}; "
        f"env={explicit_val}; openai={openai_like}; hf={hf_like}; status=401"
    )

    masked = redact_text(raw_log, secrets=("", explicit_val))

    assert explicit_val not in masked
    assert bearer_val not in masked
    assert openai_like not in masked
    assert hf_like not in masked
    assert "status=401" in masked
    assert f"Bearer {REDACTED}" in masked
    assert masked.count(REDACTED) == 4
