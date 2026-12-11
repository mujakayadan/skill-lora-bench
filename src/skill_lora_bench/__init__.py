"""skill_lora_bench package public API."""

from __future__ import annotations

from skill_lora_bench.arm1 import evaluate_response, format_system_prompt, run_arm1, write_traces
from skill_lora_bench.arm2 import compute_routing_metrics, run_arm2
from skill_lora_bench.corpus import compute_corpus_hash, load_eval_suite, load_skill_corpus
from skill_lora_bench.inference import (
    InferenceClientError,
    InferenceRequest,
    InferenceResponse,
    InferenceTransport,
    MockInferenceTransport,
    OpenAIInferenceClient,
)
from skill_lora_bench.models import (
    VALID_ARMS,
    ArmName,
    BenchmarkManifest,
    EvalCase,
    ModelRef,
    RoutingMetrics,
    RunTrace,
    SchemaValidationError,
    SkillDoc,
    to_json,
    to_json_value,
)
from skill_lora_bench.router_client import (
    MockExpert,
    MockRouterClient,
    RouterClient,
    RouterClientError,
    RouteRequest,
    RouteResponse,
    RouterTransport,
)
from skill_lora_bench.security import (
    REDACTED,
    assert_pinned_revision,
    redact_headers,
    redact_text,
    validate_model_ref,
)

__all__ = [
    "REDACTED",
    "VALID_ARMS",
    "ArmName",
    "BenchmarkManifest",
    "EvalCase",
    "InferenceClientError",
    "InferenceRequest",
    "InferenceResponse",
    "InferenceTransport",
    "MockExpert",
    "MockInferenceTransport",
    "MockRouterClient",
    "ModelRef",
    "OpenAIInferenceClient",
    "RouteRequest",
    "RouteResponse",
    "RouterClient",
    "RouterClientError",
    "RouterTransport",
    "RoutingMetrics",
    "RunTrace",
    "SchemaValidationError",
    "SkillDoc",
    "assert_pinned_revision",
    "compute_corpus_hash",
    "compute_routing_metrics",
    "evaluate_response",
    "format_system_prompt",
    "load_eval_suite",
    "load_skill_corpus",
    "redact_headers",
    "redact_text",
    "run_arm1",
    "run_arm2",
    "to_json",
    "to_json_value",
    "validate_model_ref",
    "write_traces",
]
