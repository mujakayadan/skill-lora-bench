"""skill_lora_bench package public API."""

from __future__ import annotations

from skill_lora_bench.arm1 import evaluate_response, format_system_prompt, run_arm1, write_traces
from skill_lora_bench.arm2 import compute_routing_metrics, has_policy_violation, run_arm2
from skill_lora_bench.arm3 import run_arm3
from skill_lora_bench.arm4 import run_arm4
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
from skill_lora_bench.rag_bm25 import BM25Index, run_rag_bm25
from skill_lora_bench.report import render_markdown_report, write_report_artifacts
from skill_lora_bench.rl_train import (
    RLAdapterMetadata,
    RLTrainConfig,
    SEALReplaySample,
    build_seal_replay_batch,
    compute_rl_adapter_id,
    train_rl_orchestrator,
)
from skill_lora_bench.rollout import (
    DefaultWorkerExecutor,
    MultiTurnRolloutEnv,
    RolloutTrajectory,
    RolloutTurn,
    WorkerExecutor,
    WorkerResult,
    compact_worker_summary,
    compute_exploration_diversity,
    format_rollout_summary_jsonl,
    score_turn_exploration,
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
    "BM25Index",
    "BenchmarkManifest",
    "BenchmarkSummary",
    "DefaultWorkerExecutor",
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
    "MultiTurnRolloutEnv",
    "OpenAIInferenceClient",
    "PairedDelta",
    "RLAdapterMetadata",
    "RLTrainConfig",
    "RolloutTrajectory",
    "RolloutTurn",
    "RouteRequest",
    "RouteResponse",
    "RouterClient",
    "RouterClientError",
    "RouterTransport",
    "RoutingMetrics",
    "RunTrace",
    "SEALReplaySample",
    "SchemaValidationError",
    "SkillDoc",
    "TrajectoryDataset",
    "TrajectorySample",
    "WorkerExecutor",
    "WorkerResult",
    "aggregate_runs",
    "assert_pinned_revision",
    "build_parser",
    "build_seal_replay_batch",
    "compact_worker_summary",
    "compute_adapter_id",
    "compute_corpus_hash",
    "compute_exploration_diversity",
    "compute_rl_adapter_id",
    "compute_routing_metrics",
    "distill_skill_adapter",
    "evaluate_response",
    "format_rollout_summary_jsonl",
    "format_system_prompt",
    "generate_teacher_trajectories",
    "has_policy_violation",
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
    "run_arm4",
    "run_rag_bm25",
    "score_turn_exploration",
    "to_json",
    "to_json_value",
    "train_rl_orchestrator",
    "validate_model_ref",
    "write_report_artifacts",
    "write_traces",
    "write_trajectories_jsonl",
]
