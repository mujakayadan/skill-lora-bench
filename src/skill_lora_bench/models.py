"""Typed benchmark data models and deterministic JSON serialization helpers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Self, cast

ArmName = Literal[
    "full-prompt",
    "rag-bm25",
    "moe-prompt",
    "moe-lora-sft",
    "moe-lora-hybrid",
    "moe-lora-rl",
    "orch-lora-hybrid",
]
VALID_ARMS: tuple[ArmName, ...] = (
    "full-prompt",
    "rag-bm25",
    "moe-prompt",
    "moe-lora-sft",
    "moe-lora-hybrid",
    "moe-lora-rl",
    "orch-lora-hybrid",
)


class SchemaValidationError(ValueError):
    """Raised when a benchmark schema or fixture fails validation."""

    def __init__(self, field: str, message: str) -> None:
        self.field = field
        self.message = message
        super().__init__(f"{field}: {message}")


def _require_mapping(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise SchemaValidationError(field, "must be a JSON object")
    for key in value:
        if not isinstance(key, str):
            raise SchemaValidationError(field, "object keys must be strings")
    return cast(Mapping[str, object], value)


def _require_str(
    data: Mapping[str, object],
    key: str,
    field: str,
    *,
    allow_empty: bool = False,
) -> str:
    if key not in data:
        raise SchemaValidationError(field, "is required")
    value = data[key]
    if not isinstance(value, str):
        raise SchemaValidationError(field, "must be a string")
    if not allow_empty and not value.strip():
        raise SchemaValidationError(field, "must not be empty")
    return value


def _optional_str(
    data: Mapping[str, object],
    key: str,
    field: str,
    *,
    default: str = "",
) -> str:
    if key not in data or data[key] is None:
        return default
    value = data[key]
    if not isinstance(value, str):
        raise SchemaValidationError(field, "must be a string")
    return value


def _optional_nullable_str(
    data: Mapping[str, object],
    key: str,
    field: str,
) -> str | None:
    if key not in data or data[key] is None:
        return None
    value = data[key]
    if not isinstance(value, str):
        raise SchemaValidationError(field, "must be a string or null")
    if not value.strip():
        raise SchemaValidationError(field, "must not be empty when provided")
    return value


def _optional_bool(
    data: Mapping[str, object],
    key: str,
    field: str,
    *,
    default: bool,
) -> bool:
    if key not in data:
        return default
    value = data[key]
    if not isinstance(value, bool):
        raise SchemaValidationError(field, "must be a boolean")
    return value


def _require_bool(data: Mapping[str, object], key: str, field: str) -> bool:
    if key not in data:
        raise SchemaValidationError(field, "is required")
    value = data[key]
    if not isinstance(value, bool):
        raise SchemaValidationError(field, "must be a boolean")
    return value


def _require_int(
    data: Mapping[str, object],
    key: str,
    field: str,
    *,
    min_value: int | None = None,
) -> int:
    if key not in data:
        raise SchemaValidationError(field, "is required")
    return _validate_int(data[key], field, min_value=min_value)


def _optional_int(
    data: Mapping[str, object],
    key: str,
    field: str,
    *,
    default: int,
    min_value: int | None = None,
) -> int:
    if key not in data:
        return default
    return _validate_int(data[key], field, min_value=min_value)


def _validate_int(value: object, field: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaValidationError(field, "must be an integer")
    if min_value is not None and value < min_value:
        raise SchemaValidationError(field, f"must be >= {min_value}")
    return value


def _require_float(
    data: Mapping[str, object],
    key: str,
    field: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if key not in data:
        raise SchemaValidationError(field, "is required")
    return _validate_float(data[key], field, min_value=min_value, max_value=max_value)


def _optional_float(
    data: Mapping[str, object],
    key: str,
    field: str,
    *,
    default: float,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if key not in data:
        return default
    return _validate_float(data[key], field, min_value=min_value, max_value=max_value)


def _optional_nullable_float(
    data: Mapping[str, object],
    key: str,
    field: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float | None:
    if key not in data or data[key] is None:
        return None
    return _validate_float(data[key], field, min_value=min_value, max_value=max_value)


def _validate_float(
    value: object,
    field: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SchemaValidationError(field, "must be a number")
    number = float(value)
    if min_value is not None and number < min_value:
        raise SchemaValidationError(field, f"must be >= {min_value}")
    if max_value is not None and number > max_value:
        raise SchemaValidationError(field, f"must be <= {max_value}")
    return number


def _require_str_tuple(
    data: Mapping[str, object],
    key: str,
    field: str,
    *,
    required: bool = True,
    allow_empty_items: bool = False,
) -> tuple[str, ...]:
    if key not in data:
        if required:
            raise SchemaValidationError(field, "is required")
        return ()
    raw = data[key]
    if not isinstance(raw, list | tuple):
        raise SchemaValidationError(field, "must be a list of strings")
    items: list[str] = []
    for index, item in enumerate(raw):
        if not isinstance(item, str):
            raise SchemaValidationError(f"{field}[{index}]", "must be a string")
        if not allow_empty_items and not item.strip():
            raise SchemaValidationError(f"{field}[{index}]", "must not be empty")
        items.append(item)
    return tuple(items)


def _require_int_tuple(
    data: Mapping[str, object],
    key: str,
    field: str,
    *,
    allow_empty: bool = False,
) -> tuple[int, ...]:
    if key not in data:
        raise SchemaValidationError(field, "is required")
    raw = data[key]
    if not isinstance(raw, list | tuple):
        raise SchemaValidationError(field, "must be a list of integers")
    items = [_validate_int(item, f"{field}[{index}]") for index, item in enumerate(raw)]
    if not allow_empty and not items:
        raise SchemaValidationError(field, "must not be empty")
    return tuple(items)


def _optional_str_dict(data: Mapping[str, object], key: str, field: str) -> dict[str, str]:
    if key not in data or data[key] is None:
        return {}
    raw = data[key]
    if not isinstance(raw, Mapping):
        raise SchemaValidationError(field, "must be an object mapping strings to strings")
    result: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise SchemaValidationError(field, "keys and values must be strings")
        result[k] = v
    return result


def _validate_arm(value: object, field: str) -> ArmName:
    if not isinstance(value, str) or value not in VALID_ARMS:
        allowed = ", ".join(VALID_ARMS)
        raise SchemaValidationError(field, f"must be one of: {allowed}")
    return value


def to_json_value(value: object) -> object:
    """Convert dataclasses, tuples, and mappings into JSON-serializable primitives."""
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    if isinstance(value, tuple | list):
        return [to_json_value(item) for item in value]
    if isinstance(value, Mapping):
        return {
            str(k): to_json_value(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    return value


def to_json(value: object, *, indent: int | None = 2) -> str:
    """Serialize a benchmark model or collection into deterministic JSON."""
    return json.dumps(to_json_value(value), indent=indent, sort_keys=True, ensure_ascii=False)


@dataclass(frozen=True)
class ModelRef:
    """Reference to a base model and optional LoRA adapter."""

    model_id: str
    revision: str
    is_local: bool = False
    adapter_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "is_local": self.is_local,
            "adapter_id": self.adapter_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Validate and construct a ModelRef from a mapping."""
        mapping = _require_mapping(data, "model")
        return cls(
            model_id=_require_str(mapping, "model_id", "model.model_id"),
            revision=_require_str(mapping, "revision", "model.revision"),
            is_local=_optional_bool(mapping, "is_local", "model.is_local", default=False),
            adapter_id=_optional_nullable_str(mapping, "adapter_id", "model.adapter_id"),
        )


@dataclass(frozen=True)
class SkillDoc:
    """Parsed SKILL.md document with provenance and content digest."""

    name: str
    description: str
    body: str
    plugin: str
    relative_path: str
    content_sha256: str
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "name": self.name,
            "description": self.description,
            "body": self.body,
            "plugin": self.plugin,
            "relative_path": self.relative_path,
            "content_sha256": self.content_sha256,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Validate and construct a SkillDoc from a mapping."""
        mapping = _require_mapping(data, "skill")
        return cls(
            name=_require_str(mapping, "name", "skill.name"),
            description=_require_str(mapping, "description", "skill.description"),
            body=_require_str(mapping, "body", "skill.body", allow_empty=True),
            plugin=_require_str(mapping, "plugin", "skill.plugin"),
            relative_path=_require_str(mapping, "relative_path", "skill.relative_path"),
            content_sha256=_require_str(mapping, "content_sha256", "skill.content_sha256"),
            tags=_require_str_tuple(mapping, "tags", "skill.tags", required=False),
        )


@dataclass(frozen=True)
class EvalCase:
    """Single benchmark evaluation case with expected routing and response checks."""

    case_id: str
    prompt: str
    expected_skills: tuple[str, ...]
    expected_tools: tuple[str, ...]
    reference_answer: str = ""
    checks: tuple[str, ...] = ()
    metadata: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "case_id": self.case_id,
            "prompt": self.prompt,
            "expected_skills": list(self.expected_skills),
            "expected_tools": list(self.expected_tools),
            "reference_answer": self.reference_answer,
            "checks": list(self.checks),
            "metadata": dict(sorted(self.metadata.items())),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Validate and construct an EvalCase from a mapping."""
        mapping = _require_mapping(data, "eval_case")
        if "case_id" in mapping:
            case_id = _require_str(mapping, "case_id", "eval_case.case_id")
            if "id" in mapping and mapping["id"] != case_id:
                raise SchemaValidationError(
                    "eval_case.case_id",
                    "conflicts with eval_case.id",
                )
        elif "id" in mapping:
            case_id = _require_str(mapping, "id", "eval_case.id")
        else:
            raise SchemaValidationError("eval_case.case_id", "is required")

        return cls(
            case_id=case_id,
            prompt=_require_str(mapping, "prompt", "eval_case.prompt"),
            expected_skills=_require_str_tuple(
                mapping, "expected_skills", "eval_case.expected_skills"
            ),
            expected_tools=_require_str_tuple(
                mapping, "expected_tools", "eval_case.expected_tools"
            ),
            reference_answer=_optional_str(
                mapping, "reference_answer", "eval_case.reference_answer"
            ),
            checks=_require_str_tuple(mapping, "checks", "eval_case.checks", required=False),
            metadata=_optional_str_dict(mapping, "metadata", "eval_case.metadata"),
        )


@dataclass(frozen=True)
class BenchmarkManifest:
    """Reproducible experiment configuration manifest for a benchmark run."""

    run_id: str
    arm: ArmName
    model: ModelRef
    seeds: tuple[int, ...]
    corpus_hash: str
    top_k_experts: int = 3
    top_k_tools: int = 12
    router_threshold: float = 0.25
    temperature: float = 0.0
    max_tokens: int = 1024

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "run_id": self.run_id,
            "arm": self.arm,
            "model": self.model.to_dict(),
            "seeds": list(self.seeds),
            "corpus_hash": self.corpus_hash,
            "top_k_experts": self.top_k_experts,
            "top_k_tools": self.top_k_tools,
            "router_threshold": self.router_threshold,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Validate and construct a BenchmarkManifest from a mapping."""
        mapping = _require_mapping(data, "manifest")
        if "arm" not in mapping:
            raise SchemaValidationError("manifest.arm", "is required")
        if "model" not in mapping:
            raise SchemaValidationError("manifest.model", "is required")
        return cls(
            run_id=_require_str(mapping, "run_id", "manifest.run_id"),
            arm=_validate_arm(mapping["arm"], "manifest.arm"),
            model=ModelRef.from_dict(_require_mapping(mapping["model"], "manifest.model")),
            seeds=_require_int_tuple(mapping, "seeds", "manifest.seeds"),
            corpus_hash=_require_str(mapping, "corpus_hash", "manifest.corpus_hash"),
            top_k_experts=_optional_int(
                mapping, "top_k_experts", "manifest.top_k_experts", default=3, min_value=1
            ),
            top_k_tools=_optional_int(
                mapping, "top_k_tools", "manifest.top_k_tools", default=12, min_value=1
            ),
            router_threshold=_optional_float(
                mapping,
                "router_threshold",
                "manifest.router_threshold",
                default=0.25,
                min_value=0.0,
                max_value=1.0,
            ),
            temperature=_optional_float(
                mapping, "temperature", "manifest.temperature", default=0.0, min_value=0.0
            ),
            max_tokens=_optional_int(
                mapping, "max_tokens", "manifest.max_tokens", default=1024, min_value=1
            ),
        )


@dataclass(frozen=True)
class RoutingMetrics:
    """Per-case routing telemetry and precision/recall/F1 metrics."""

    selected_experts: tuple[str, ...]
    selected_tools: tuple[str, ...]
    routing_precision: float
    routing_recall: float
    routing_f1: float
    router_latency_ms: float
    policy_violation: bool = False

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "selected_experts": list(self.selected_experts),
            "selected_tools": list(self.selected_tools),
            "routing_precision": self.routing_precision,
            "routing_recall": self.routing_recall,
            "routing_f1": self.routing_f1,
            "router_latency_ms": self.router_latency_ms,
            "policy_violation": self.policy_violation,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Validate and construct RoutingMetrics from a mapping."""
        mapping = _require_mapping(data, "routing")
        return cls(
            selected_experts=_require_str_tuple(
                mapping, "selected_experts", "routing.selected_experts"
            ),
            selected_tools=_require_str_tuple(mapping, "selected_tools", "routing.selected_tools"),
            routing_precision=_require_float(
                mapping,
                "routing_precision",
                "routing.routing_precision",
                min_value=0.0,
                max_value=1.0,
            ),
            routing_recall=_require_float(
                mapping,
                "routing_recall",
                "routing.routing_recall",
                min_value=0.0,
                max_value=1.0,
            ),
            routing_f1=_require_float(
                mapping,
                "routing_f1",
                "routing.routing_f1",
                min_value=0.0,
                max_value=1.0,
            ),
            router_latency_ms=_require_float(
                mapping, "router_latency_ms", "routing.router_latency_ms", min_value=0.0
            ),
            policy_violation=_optional_bool(
                mapping, "policy_violation", "routing.policy_violation", default=False
            ),
        )


@dataclass(frozen=True)
class RunTrace:
    """Recorded execution trace for a single (arm, seed, eval case)."""

    run_id: str
    arm: ArmName
    seed: int
    case_id: str
    model_id: str
    revision: str
    input_tokens: int
    output_tokens: int
    ttft_ms: float
    total_latency_ms: float
    response_text: str
    passed: bool
    routing: RoutingMetrics | None = None
    system_prompt_sha256: str = ""
    exploration_diversity: float | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "run_id": self.run_id,
            "arm": self.arm,
            "seed": self.seed,
            "case_id": self.case_id,
            "model_id": self.model_id,
            "revision": self.revision,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "ttft_ms": self.ttft_ms,
            "total_latency_ms": self.total_latency_ms,
            "response_text": self.response_text,
            "passed": self.passed,
            "routing": self.routing.to_dict() if self.routing is not None else None,
            "system_prompt_sha256": self.system_prompt_sha256,
            "exploration_diversity": self.exploration_diversity,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Validate and construct a RunTrace from a mapping."""
        mapping = _require_mapping(data, "trace")
        if "arm" not in mapping:
            raise SchemaValidationError("trace.arm", "is required")
        raw_routing = mapping.get("routing")
        routing = (
            RoutingMetrics.from_dict(_require_mapping(raw_routing, "trace.routing"))
            if raw_routing is not None
            else None
        )
        return cls(
            run_id=_require_str(mapping, "run_id", "trace.run_id"),
            arm=_validate_arm(mapping["arm"], "trace.arm"),
            seed=_require_int(mapping, "seed", "trace.seed"),
            case_id=_require_str(mapping, "case_id", "trace.case_id"),
            model_id=_require_str(mapping, "model_id", "trace.model_id"),
            revision=_require_str(mapping, "revision", "trace.revision"),
            input_tokens=_require_int(mapping, "input_tokens", "trace.input_tokens", min_value=0),
            output_tokens=_require_int(
                mapping, "output_tokens", "trace.output_tokens", min_value=0
            ),
            ttft_ms=_require_float(mapping, "ttft_ms", "trace.ttft_ms", min_value=0.0),
            total_latency_ms=_require_float(
                mapping, "total_latency_ms", "trace.total_latency_ms", min_value=0.0
            ),
            response_text=_require_str(
                mapping, "response_text", "trace.response_text", allow_empty=True
            ),
            passed=_require_bool(mapping, "passed", "trace.passed"),
            routing=routing,
            system_prompt_sha256=_optional_str(
                mapping, "system_prompt_sha256", "trace.system_prompt_sha256"
            ),
            exploration_diversity=_optional_nullable_float(
                mapping,
                "exploration_diversity",
                "trace.exploration_diversity",
                min_value=0.0,
            ),
        )
