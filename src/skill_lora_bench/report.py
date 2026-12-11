"""Markdown and JSON scorecard rendering for multi-seed benchmark summaries."""

from __future__ import annotations

from pathlib import Path

from skill_lora_bench.metrics import BenchmarkSummary
from skill_lora_bench.models import to_json


def _fmt_opt(value: float | None, precision: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{precision}f}"


def render_markdown_report(summary: BenchmarkSummary) -> str:
    """Render a reproducible Markdown benchmark scorecard."""
    lines: list[str] = [
        f"# Skill LoRA Bench Report: `{summary.run_id}`",
        "",
    ]
    if summary.corpus_hash:
        lines.append(f"- **Corpus SHA-256:** `{summary.corpus_hash}`")
    lines.append(
        f"- **Regressions:** {len(summary.regressions)}"
        + ("" if not summary.regressions else " (`" + "; ".join(summary.regressions) + "`)")
    )
    lines.extend(
        [
            "",
            "## Per-arm results",
            "",
            "| Arm | Seeds | Traces | Pass rate (mean ± std) | Input tokens (mean ± std) | TTFT ms (mean ± std) | Routing F1 | Router p95 ms | Policy violation | Exploration diversity |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for arm, item in summary.arms.items():
        seeds_str = ",".join(str(seed) for seed in item.seeds)
        lines.append(
            f"| `{arm}` | {seeds_str} | {item.num_traces} | "
            f"{item.pass_rate_mean:.3f} ± {item.pass_rate_std:.3f} | "
            f"{item.input_tokens_mean:.1f} ± {item.input_tokens_std:.1f} | "
            f"{item.ttft_ms_mean:.2f} ± {item.ttft_ms_std:.2f} | "
            f"{_fmt_opt(item.routing_f1_mean)} | "
            f"{_fmt_opt(item.router_latency_ms_p95, precision=2)} | "
            f"{_fmt_opt(item.policy_violation_rate)} | "
            f"{_fmt_opt(item.exploration_diversity_mean)} |"
        )

    if summary.deltas_vs_arm1:
        lines.extend(
            [
                "",
                "## Paired deltas vs. Arm 1 (`full-prompt`)",
                "",
                "| Arm | Pass rate delta | Input token reduction | TTFT reduction |",
                "|---|---:|---:|---:|",
            ]
        )
        for arm, delta in summary.deltas_vs_arm1.items():
            lines.append(
                f"| `{arm}` | {delta.pass_rate_delta:+.3f} | "
                f"{delta.input_token_reduction_pct:+.1f}% | "
                f"{delta.ttft_reduction_pct:+.1f}% |"
            )

    if summary.deltas_arm4_vs_arm3 is not None:
        d43 = summary.deltas_arm4_vs_arm3
        lines.extend(
            [
                "",
                f"## Arm 4 (`moe-lora-rl`) vs. Arm 3 (`{d43.baseline_arm}`)",
                "",
                "| Pass rate delta | Input token reduction | TTFT reduction | Exploration diversity ratio |",
                "|---:|---:|---:|---:|",
                f"| {d43.pass_rate_delta:+.3f} | {d43.input_token_reduction_pct:+.1f}% | "
                f"{d43.ttft_reduction_pct:+.1f}% | {_fmt_opt(d43.exploration_diversity_ratio, precision=2)}x |",
            ]
        )

    return "\n".join(lines) + "\n"


def write_report_artifacts(summary: BenchmarkSummary, output_dir: Path) -> tuple[Path, Path]:
    """Write ``summary.json`` and ``report.md`` into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    report_path = output_dir / "report.md"

    summary_path.write_text(to_json(summary.to_dict(), indent=2) + "\n", encoding="utf-8")
    report_path.write_text(render_markdown_report(summary), encoding="utf-8")
    return summary_path, report_path
