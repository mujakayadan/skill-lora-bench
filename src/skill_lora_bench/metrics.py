"""Multi-seed benchmark metrics aggregation and paired arm comparison."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from skill_lora_bench.models import VALID_ARMS, ArmName, RunTrace, SchemaValidationError


@dataclass(frozen=True)
class ArmSummary:
    """Aggregated multi-seed metrics for a single benchmark arm."""

    arm: ArmName
    seeds: tuple[int, ...]
    num_traces: int
    pass_rate_mean: float
    pass_rate_std: float
    input_tokens_mean: float
    input_tokens_std: float
    output_tokens_mean: float
    ttft_ms_mean: float
    ttft_ms_std: float
    total_latency_ms_mean: float
    routing_precision_mean: float | None
    routing_recall_mean: float | None
    routing_f1_mean: float | None
    router_latency_ms_p95: float | None
    exploration_diversity_mean: float | None = None
    policy_violation_rate: float | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "arm": self.arm,
            "seeds": list(self.seeds),
            "num_traces": self.num_traces,
            "pass_rate_mean": self.pass_rate_mean,
            "pass_rate_std": self.pass_rate_std,
            "input_tokens_mean": self.input_tokens_mean,
            "input_tokens_std": self.input_tokens_std,
            "output_tokens_mean": self.output_tokens_mean,
            "ttft_ms_mean": self.ttft_ms_mean,
            "ttft_ms_std": self.ttft_ms_std,
            "total_latency_ms_mean": self.total_latency_ms_mean,
            "routing_precision_mean": self.routing_precision_mean,
            "routing_recall_mean": self.routing_recall_mean,
            "routing_f1_mean": self.routing_f1_mean,
            "router_latency_ms_p95": self.router_latency_ms_p95,
            "exploration_diversity_mean": self.exploration_diversity_mean,
            "policy_violation_rate": self.policy_violation_rate,
        }


@dataclass(frozen=True)
class PairedDelta:
    """Paired delta of a target arm relative to a baseline arm."""

    arm: ArmName
    baseline_arm: ArmName
    pass_rate_delta: float
    input_token_reduction_pct: float
    ttft_reduction_pct: float
    exploration_diversity_ratio: float | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "arm": self.arm,
            "baseline_arm": self.baseline_arm,
            "pass_rate_delta": self.pass_rate_delta,
            "input_token_reduction_pct": self.input_token_reduction_pct,
            "ttft_reduction_pct": self.ttft_reduction_pct,
            "exploration_diversity_ratio": self.exploration_diversity_ratio,
        }


@dataclass(frozen=True)
class BenchmarkSummary:
    """Full cross-arm multi-seed benchmark scorecard."""

    run_id: str
    corpus_hash: str
    arms: dict[ArmName, ArmSummary]
    deltas_vs_arm1: dict[ArmName, PairedDelta]
    deltas_arm4_vs_arm3: PairedDelta | None
    regressions: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "run_id": self.run_id,
            "corpus_hash": self.corpus_hash,
            "arms": {arm: summary.to_dict() for arm, summary in self.arms.items()},
            "deltas_vs_arm1": {arm: delta.to_dict() for arm, delta in self.deltas_vs_arm1.items()},
            "deltas_arm4_vs_arm3": (
                self.deltas_arm4_vs_arm3.to_dict() if self.deltas_arm4_vs_arm3 is not None else None
            ),
            "regressions": list(self.regressions),
        }


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean_val = statistics.mean(values)
    std_val = statistics.stdev(values) if len(values) >= 2 else 0.0
    return mean_val, std_val


def _p95(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[rank]


def _summarize_arm(arm: ArmName, arm_traces: Sequence[RunTrace]) -> ArmSummary:
    by_seed: dict[int, list[RunTrace]] = defaultdict(list)
    for trace in arm_traces:
        by_seed[trace.seed].append(trace)

    sorted_seeds = tuple(sorted(by_seed))
    seed_pass_rates = [
        statistics.mean(1.0 if item.passed else 0.0 for item in by_seed[seed])
        for seed in sorted_seeds
    ]
    seed_input_tokens = [
        statistics.mean(float(item.input_tokens) for item in by_seed[seed]) for seed in sorted_seeds
    ]
    seed_output_tokens = [
        statistics.mean(float(item.output_tokens) for item in by_seed[seed])
        for seed in sorted_seeds
    ]
    seed_ttft = [statistics.mean(item.ttft_ms for item in by_seed[seed]) for seed in sorted_seeds]
    seed_latency = [
        statistics.mean(item.total_latency_ms for item in by_seed[seed]) for seed in sorted_seeds
    ]

    pass_mean, pass_std = _mean_std(seed_pass_rates)
    in_mean, in_std = _mean_std(seed_input_tokens)
    out_mean, _ = _mean_std(seed_output_tokens)
    ttft_mean, ttft_std = _mean_std(seed_ttft)
    latency_mean, _ = _mean_std(seed_latency)

    routed = [trace.routing for trace in arm_traces if trace.routing is not None]
    precision_mean = statistics.mean(item.routing_precision for item in routed) if routed else None
    recall_mean = statistics.mean(item.routing_recall for item in routed) if routed else None
    f1_mean = statistics.mean(item.routing_f1 for item in routed) if routed else None
    router_p95 = _p95([item.router_latency_ms for item in routed])
    policy_violation_rate = (
        statistics.mean(1.0 if item.policy_violation else 0.0 for item in routed)
        if routed
        else None
    )

    diversity_values = [
        trace.exploration_diversity
        for trace in arm_traces
        if trace.exploration_diversity is not None
    ]
    diversity_mean = statistics.mean(diversity_values) if diversity_values else None

    return ArmSummary(
        arm=arm,
        seeds=sorted_seeds,
        num_traces=len(arm_traces),
        pass_rate_mean=pass_mean,
        pass_rate_std=pass_std,
        input_tokens_mean=in_mean,
        input_tokens_std=in_std,
        output_tokens_mean=out_mean,
        ttft_ms_mean=ttft_mean,
        ttft_ms_std=ttft_std,
        total_latency_ms_mean=latency_mean,
        routing_precision_mean=precision_mean,
        routing_recall_mean=recall_mean,
        routing_f1_mean=f1_mean,
        router_latency_ms_p95=router_p95,
        exploration_diversity_mean=diversity_mean,
        policy_violation_rate=policy_violation_rate,
    )


def _compute_paired_delta(target: ArmSummary, baseline: ArmSummary) -> PairedDelta:
    pass_delta = target.pass_rate_mean - baseline.pass_rate_mean
    token_reduction_pct = (
        ((baseline.input_tokens_mean - target.input_tokens_mean) / baseline.input_tokens_mean)
        * 100.0
        if baseline.input_tokens_mean > 0.0
        else 0.0
    )
    ttft_reduction_pct = (
        ((baseline.ttft_ms_mean - target.ttft_ms_mean) / baseline.ttft_ms_mean) * 100.0
        if baseline.ttft_ms_mean > 0.0
        else 0.0
    )
    diversity_ratio: float | None = None
    if (
        target.exploration_diversity_mean is not None
        and baseline.exploration_diversity_mean is not None
        and baseline.exploration_diversity_mean > 0.0
    ):
        diversity_ratio = target.exploration_diversity_mean / baseline.exploration_diversity_mean

    return PairedDelta(
        arm=target.arm,
        baseline_arm=baseline.arm,
        pass_rate_delta=pass_delta,
        input_token_reduction_pct=token_reduction_pct,
        ttft_reduction_pct=ttft_reduction_pct,
        exploration_diversity_ratio=diversity_ratio,
    )


def aggregate_runs(
    traces: Sequence[RunTrace],
    *,
    run_id: str = "",
    corpus_hash: str = "",
    max_pass_rate_drop: float = 0.0,
) -> BenchmarkSummary:
    """Aggregate traces by arm across seeds, compute paired deltas, and flag regressions."""
    if not traces:
        raise SchemaValidationError("traces", "must contain at least one RunTrace")
    if max_pass_rate_drop < 0.0:
        raise SchemaValidationError("max_pass_rate_drop", "must be >= 0.0")

    grouped: dict[ArmName, list[RunTrace]] = defaultdict(list)
    for trace in traces:
        grouped[trace.arm].append(trace)

    arms: dict[ArmName, ArmSummary] = {}
    for arm in VALID_ARMS:
        if arm in grouped:
            arms[arm] = _summarize_arm(arm, grouped[arm])

    resolved_run_id = run_id or traces[0].run_id
    deltas_vs_arm1: dict[ArmName, PairedDelta] = {}
    regressions: list[str] = []

    arm1 = arms.get("full-prompt")
    if arm1 is not None:
        for arm in VALID_ARMS:
            if arm == "full-prompt" or arm not in arms:
                continue
            summary = arms[arm]
            delta = _compute_paired_delta(summary, arm1)
            deltas_vs_arm1[arm] = delta
            if delta.pass_rate_delta < -max_pass_rate_drop:
                regressions.append(
                    f"{arm}: pass_rate_mean={summary.pass_rate_mean:.3f} dropped "
                    f"{abs(delta.pass_rate_delta):.3f} below full-prompt ({arm1.pass_rate_mean:.3f})"
                )

    deltas_arm4_vs_arm3: PairedDelta | None = None
    if "moe-lora-rl" in arms:
        if "moe-lora-hybrid" in arms:
            deltas_arm4_vs_arm3 = _compute_paired_delta(
                arms["moe-lora-rl"], arms["moe-lora-hybrid"]
            )
        elif "moe-lora-sft" in arms:
            deltas_arm4_vs_arm3 = _compute_paired_delta(arms["moe-lora-rl"], arms["moe-lora-sft"])

    return BenchmarkSummary(
        run_id=resolved_run_id,
        corpus_hash=corpus_hash,
        arms=arms,
        deltas_vs_arm1=deltas_vs_arm1,
        deltas_arm4_vs_arm3=deltas_arm4_vs_arm3,
        regressions=tuple(regressions),
    )
