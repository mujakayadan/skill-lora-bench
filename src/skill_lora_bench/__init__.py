"""skill_lora_bench package public API."""

from __future__ import annotations

from skill_lora_bench.arm1 import evaluate_response, format_system_prompt, run_arm1, write_traces
from skill_lora_bench.arm2 import compute_routing_metrics, run_arm2
from skill_lora_bench.arm3 import run_arm3
from skill_lora_bench.cli import build_parser, main
from skill_lora_bench.corpus import compute_corpus_hash, load_eval_suite, load_skill_corpus
from skill_lora_bench.distill import (
    AdapterMetadata,
    DistillConfig,
    compute_adapter_id,
    distill_skill_adapter,
)
from skill_lora_bench.inference import (
    InferenceClientError,
    InferenceRequest,
    InferenceResponse,
    InferenceTransport,
    MockInferenceTransport,
    OpenAIInferenceClient,
)
from skill_lora_bench.metrics import ArmSummary, BenchmarkSummary, PairedDelta, aggregate_runs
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
from skill_lora_bench.report import render_markdown_report, write_report_artifacts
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
from skill_lora_bench.trajectories import (
    DEFAULT_MINIMAL_SYSTEM_PROMPT,
    TrajectoryDataset,
    TrajectorySample,
    generate_teacher_trajectories,
    load_trajectories_jsonl,
    write_trajectories_jsonl,
)

__all__ = [
    "DEFAULT_MINIMAL_SYSTEM_PROMPT",
    "REDACTED",
    "VALID_ARMS",
    "AdapterMetadata",
    "ArmName",
    "ArmSummary",
    "BenchmarkManifest",
    "BenchmarkSummary",
    "DistillConfig",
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
    "PairedDelta",
    "RouteRequest",
    "RouteResponse",
    "RouterClient",
    "RouterClientError",
    "RouterTransport",
    "RoutingMetrics",
    "RunTrace",
    "SchemaValidationError",
    "SkillDoc",
    "TrajectoryDataset",
    "TrajectorySample",
    "aggregate_runs",
    "assert_pinned_revision",
    "build_parser",
    "compute_adapter_id",
    "compute_corpus_hash",
    "compute_routing_metrics",
    "distill_skill_adapter",
    "evaluate_response",
    "format_system_prompt",
    "generate_teacher_trajectories",
    "load_eval_suite",
    "load_skill_corpus",
    "load_trajectories_jsonl",
    "main",
    "redact_headers",
    "redact_text",
    "render_markdown_report",
    "run_arm1",
    "run_arm2",
    "run_arm3",
    "to_json",
    "to_json_value",
    "validate_model_ref",
    "write_report_artifacts",
    "write_traces",
    "write_trajectories_jsonl",
]
