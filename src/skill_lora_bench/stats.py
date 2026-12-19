"""Statistical rigor utilities for benchmark result JSON/JSONL analysis.

Provides:
- Stratified bootstrap confidence intervals (deterministic RNG, default 10,000 resamples)
  for pass rate, F1, input token count, and TTFT.
- Exact paired McNemar test (two-sided binomial p-value) comparing two arms on identical
  ``(case_id, seed)`` pairs.
- Failure taxonomy aggregation across ``wrong_tool``, ``missing_tool``, ``extra_tool``,
  ``bad_args``, ``policy_violation``, ``router_miss``, and ``parse_or_empty`` with
  Markdown and LaTeX table exporters.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from skill_lora_bench.models import RunTrace, SchemaValidationError

FailureCategory = Literal[
    "wrong_tool",
    "missing_tool",
    "extra_tool",
    "bad_args",
    "policy_violation",
    "router_miss",
    "parse_or_empty",
]

FAILURE_CATEGORIES: tuple[FailureCategory, ...] = (
    "wrong_tool",
    "missing_tool",
    "extra_tool",
    "bad_args",
    "policy_violation",
    "router_miss",
    "parse_or_empty",
)

_FAILURE_CATEGORY_SET: frozenset[str] = frozenset(FAILURE_CATEGORIES)


def _normalize_trace_mapping(item: RunTrace | Mapping[str, object]) -> dict[str, object]:
    if isinstance(item, RunTrace):
        return item.to_dict()
    if isinstance(item, Mapping):
        return {str(k): v for k, v in item.items()}
    raise SchemaValidationError("trace", "must be a RunTrace or mapping")


def load_trace_records(path: Path | str) -> list[dict[str, object]]:
    """Load trace dictionaries from a benchmark ``.json`` or ``.jsonl`` file."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Trace file not found: {source}")
    text = source.read_text(encoding="utf-8").strip()
    if not text:
        return []

    if source.suffix.lower() == ".jsonl":
        records: list[dict[str, object]] = []
        for idx, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SchemaValidationError(
                    f"{source.name}:L{idx}",
                    f"invalid JSON: {exc.msg}",
                ) from exc
            if not isinstance(parsed, dict):
                raise SchemaValidationError(
                    f"{source.name}:L{idx}",
                    "each JSONL line must be a JSON object",
                )
            records.append(parsed)
        return records

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(source.name, f"invalid JSON: {exc.msg}") from exc

    if isinstance(parsed, list):
        out: list[dict[str, object]] = []
        for idx, item in enumerate(parsed):
            if not isinstance(item, dict):
                raise SchemaValidationError(f"{source.name}[{idx}]", "trace must be a JSON object")
            out.append(item)
        return out

    if isinstance(parsed, dict):
        nested = parsed.get("traces")
        if isinstance(nested, list):
            out = []
            for idx, item in enumerate(nested):
                if not isinstance(item, dict):
                    raise SchemaValidationError(
                        f"{source.name}.traces[{idx}]",
                        "trace must be a JSON object",
                    )
                out.append(item)
            return out
        return [parsed]

    raise SchemaValidationError(source.name, "expected JSON array, JSON object, or JSONL")


@dataclass(frozen=True)
class BootstrapCI:
    """Stratified bootstrap confidence interval for a benchmark metric."""

    metric: str
    estimate: float
    ci_low: float
    ci_high: float
    confidence_level: float
    n_resamples: int
    n_samples: int
    n_strata: int
    seed: int

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "metric": self.metric,
            "estimate": self.estimate,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "confidence_level": self.confidence_level,
            "n_resamples": self.n_resamples,
            "n_samples": self.n_samples,
            "n_strata": self.n_strata,
            "seed": self.seed,
        }


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile for ``q`` in ``[0, 1]``."""
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def stratified_bootstrap_ci(
    values: Mapping[str, Sequence[float]] | Sequence[float],
    *,
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
    metric: str = "metric",
) -> BootstrapCI:
    """Compute a deterministic stratified percentile bootstrap confidence interval.

    Each stratum is resampled independently with replacement preserving stratum
    sizes, and the overall weighted mean is computed on every resample.
    """
    if n_resamples < 1:
        raise SchemaValidationError("n_resamples", "must be >= 1")
    if not (0.0 < confidence_level < 1.0):
        raise SchemaValidationError("confidence_level", "must be strictly between 0 and 1")

    if isinstance(values, Mapping):
        mapping = cast(Mapping[str, Sequence[float]], values)
        strata: list[tuple[str, list[float]]] = []
        for key in sorted(mapping):
            seq = [float(v) for v in mapping[key]]
            if seq:
                strata.append((str(key), seq))
    else:
        seq = [float(v) for v in values]
        strata = [("all", seq)] if seq else []

    if not strata:
        raise SchemaValidationError("values", "must contain at least one numeric observation")

    all_values = [val for _, stratum_vals in strata for val in stratum_vals]
    total_n = len(all_values)
    estimate = statistics.fmean(all_values)

    # Fast path when every observation is identical
    if all(v == all_values[0] for v in all_values):
        return BootstrapCI(
            metric=metric,
            estimate=estimate,
            ci_low=estimate,
            ci_high=estimate,
            confidence_level=confidence_level,
            n_resamples=n_resamples,
            n_samples=total_n,
            n_strata=len(strata),
            seed=seed,
        )

    rng = random.Random(seed)  # noqa: S311 - deterministic statistical resampling
    stratum_arrays = [stratum_vals for _, stratum_vals in strata]
    stratum_sizes = [len(arr) for arr in stratum_arrays]
    inv_total_n = 1.0 / float(total_n)

    boot_means: list[float] = []
    for _ in range(n_resamples):
        acc = 0.0
        for arr, size in zip(stratum_arrays, stratum_sizes, strict=True):
            if size == 1:
                acc += arr[0]
            else:
                acc += sum(rng.choices(arr, k=size))
        boot_means.append(acc * inv_total_n)

    boot_means.sort()
    alpha = 1.0 - confidence_level
    ci_low = _percentile(boot_means, alpha / 2.0)
    ci_high = _percentile(boot_means, 1.0 - alpha / 2.0)

    return BootstrapCI(
        metric=metric,
        estimate=estimate,
        ci_low=ci_low,
        ci_high=ci_high,
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        n_samples=total_n,
        n_strata=len(strata),
        seed=seed,
    )


def _extract_stratum_key(trace: Mapping[str, object], stratify_by: str) -> str:
    val = trace.get(stratify_by)
    if val is not None and str(val).strip():
        return str(val)
    if stratify_by != "seed" and trace.get("seed") is not None:
        return f"seed={trace['seed']}"
    return "all"


def _extract_f1(trace: Mapping[str, object]) -> float | None:
    raw_f1 = trace.get("tool_f1")
    if isinstance(raw_f1, int | float) and not isinstance(raw_f1, bool):
        return float(raw_f1)
    routing = trace.get("routing")
    if isinstance(routing, Mapping):
        r_f1 = routing.get("routing_f1")
        if isinstance(r_f1, int | float) and not isinstance(r_f1, bool):
            return float(r_f1)
    return None


def summarize_traces_bootstrap(
    traces: Sequence[RunTrace | Mapping[str, object]],
    *,
    stratify_by: str = "category",
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, BootstrapCI]:
    """Compute stratified bootstrap CIs for pass rate, F1, input tokens, and TTFT."""
    if not traces:
        raise SchemaValidationError("traces", "must contain at least one trace")

    normalized = [_normalize_trace_mapping(item) for item in traces]
    pass_by_stratum: dict[str, list[float]] = defaultdict(list)
    f1_by_stratum: dict[str, list[float]] = defaultdict(list)
    tokens_by_stratum: dict[str, list[float]] = defaultdict(list)
    ttft_by_stratum: dict[str, list[float]] = defaultdict(list)

    for trace in normalized:
        stratum = _extract_stratum_key(trace, stratify_by)
        if "passed" in trace and isinstance(trace["passed"], bool):
            pass_by_stratum[stratum].append(1.0 if trace["passed"] else 0.0)
        f1_val = _extract_f1(trace)
        if f1_val is not None:
            f1_by_stratum[stratum].append(f1_val)
        raw_tokens = trace.get("input_tokens")
        if isinstance(raw_tokens, int | float) and not isinstance(raw_tokens, bool):
            tokens_by_stratum[stratum].append(float(raw_tokens))
        raw_ttft = trace.get("ttft_ms")
        if isinstance(raw_ttft, int | float) and not isinstance(raw_ttft, bool):
            ttft_by_stratum[stratum].append(float(raw_ttft))

    results: dict[str, BootstrapCI] = {}
    metric_specs: tuple[tuple[str, dict[str, list[float]], int], ...] = (
        ("pass_rate", pass_by_stratum, seed),
        ("f1", f1_by_stratum, seed + 1),
        ("input_tokens", tokens_by_stratum, seed + 2),
        ("ttft_ms", ttft_by_stratum, seed + 3),
    )
    for metric_name, grouped, metric_seed in metric_specs:
        if grouped:
            results[metric_name] = stratified_bootstrap_ci(
                grouped,
                n_resamples=n_resamples,
                confidence_level=confidence_level,
                seed=metric_seed,
                metric=metric_name,
            )
    return results


@dataclass(frozen=True)
class McNemarResult:
    """Result of an exact two-sided paired McNemar binomial test."""

    arm_a: str
    arm_b: str
    n_pairs: int
    both_pass: int
    a_only_pass: int
    b_only_pass: int
    both_fail: int
    discordant_pairs: int
    pass_rate_a: float
    pass_rate_b: float
    pass_rate_diff: float
    p_value: float
    significant_at_05: bool

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "arm_a": self.arm_a,
            "arm_b": self.arm_b,
            "n_pairs": self.n_pairs,
            "both_pass": self.both_pass,
            "a_only_pass": self.a_only_pass,
            "b_only_pass": self.b_only_pass,
            "both_fail": self.both_fail,
            "discordant_pairs": self.discordant_pairs,
            "pass_rate_a": self.pass_rate_a,
            "pass_rate_b": self.pass_rate_b,
            "pass_rate_diff": self.pass_rate_diff,
            "p_value": self.p_value,
            "significant_at_05": self.significant_at_05,
        }


def _exact_two_sided_binomial_p(k: int, n: int) -> float:
    """Exact two-sided p-value for ``Binomial(n, 0.5)`` with ``k = min(b, c)``."""
    if n == 0:
        return 1.0
    if k * 2 == n:
        return 1.0
    if n <= 1000:
        tail_sum = sum(math.comb(n, i) for i in range(k + 1))
        return min(1.0, float(tail_sum) / float(1 << (n - 1)))

    # Overflow-safe log-space computation for large n
    log_half_n = -n * math.log(2.0)
    lgamma_n1 = math.lgamma(n + 1)
    tail = 0.0
    for i in range(k + 1):
        log_pmf = lgamma_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(log_pmf)
    return min(1.0, 2.0 * tail)


def exact_mcnemar_test(
    a_only_pass: int,
    b_only_pass: int,
    *,
    both_pass: int = 0,
    both_fail: int = 0,
    arm_a: str = "arm_a",
    arm_b: str = "arm_b",
) -> McNemarResult:
    """Compute an exact two-sided paired McNemar test from 2x2 contingency counts."""
    for name, val in (
        ("a_only_pass", a_only_pass),
        ("b_only_pass", b_only_pass),
        ("both_pass", both_pass),
        ("both_fail", both_fail),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise SchemaValidationError(name, "must be a non-negative integer")

    n_pairs = both_pass + a_only_pass + b_only_pass + both_fail
    discordant = a_only_pass + b_only_pass
    p_value = _exact_two_sided_binomial_p(min(a_only_pass, b_only_pass), discordant)
    pass_rate_a = (both_pass + a_only_pass) / n_pairs if n_pairs > 0 else 0.0
    pass_rate_b = (both_pass + b_only_pass) / n_pairs if n_pairs > 0 else 0.0

    return McNemarResult(
        arm_a=arm_a,
        arm_b=arm_b,
        n_pairs=n_pairs,
        both_pass=both_pass,
        a_only_pass=a_only_pass,
        b_only_pass=b_only_pass,
        both_fail=both_fail,
        discordant_pairs=discordant,
        pass_rate_a=pass_rate_a,
        pass_rate_b=pass_rate_b,
        pass_rate_diff=pass_rate_b - pass_rate_a,
        p_value=p_value,
        significant_at_05=p_value < 0.05,
    )


def _index_paired_traces(
    traces: Sequence[RunTrace | Mapping[str, object]],
    label: str,
) -> tuple[dict[tuple[str, int], bool], str]:
    indexed: dict[tuple[str, int], bool] = {}
    inferred_arm = label
    for idx, item in enumerate(traces):
        rec = _normalize_trace_mapping(item)
        case_id = rec.get("case_id")
        seed = rec.get("seed")
        passed = rec.get("passed")
        if not isinstance(case_id, str) or not case_id.strip():
            raise SchemaValidationError(f"{label}[{idx}].case_id", "must be a non-empty string")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise SchemaValidationError(f"{label}[{idx}].seed", "must be an integer")
        if not isinstance(passed, bool):
            raise SchemaValidationError(f"{label}[{idx}].passed", "must be a boolean")
        key = (case_id, seed)
        if key in indexed:
            raise SchemaValidationError(
                f"{label}[{idx}]",
                f"duplicate (case_id, seed) pair: {key}",
            )
        indexed[key] = passed
        raw_arm = rec.get("arm")
        if isinstance(raw_arm, str) and raw_arm.strip() and inferred_arm == label:
            inferred_arm = raw_arm.strip()
    return indexed, inferred_arm


def paired_mcnemar_from_traces(
    traces_a: Sequence[RunTrace | Mapping[str, object]],
    traces_b: Sequence[RunTrace | Mapping[str, object]],
    *,
    arm_a: str | None = None,
    arm_b: str | None = None,
    require_exact_pairs: bool = False,
) -> McNemarResult:
    """Compare two benchmark arms via exact paired McNemar test on ``(case_id, seed)``."""
    map_a, inferred_a = _index_paired_traces(traces_a, "arm_a")
    map_b, inferred_b = _index_paired_traces(traces_b, "arm_b")

    keys_a = set(map_a)
    keys_b = set(map_b)
    if require_exact_pairs and keys_a != keys_b:
        raise SchemaValidationError(
            "pairs",
            f"arms have mismatched (case_id, seed) sets: "
            f"{len(keys_a - keys_b)} only in A, {len(keys_b - keys_a)} only in B",
        )

    common_keys = sorted(keys_a & keys_b)
    if not common_keys:
        raise SchemaValidationError("pairs", "no overlapping (case_id, seed) pairs between arms")

    both_pass = 0
    a_only_pass = 0
    b_only_pass = 0
    both_fail = 0
    for key in common_keys:
        pa = map_a[key]
        pb = map_b[key]
        if pa and pb:
            both_pass += 1
        elif pa and not pb:
            a_only_pass += 1
        elif not pa and pb:
            b_only_pass += 1
        else:
            both_fail += 1

    return exact_mcnemar_test(
        a_only_pass=a_only_pass,
        b_only_pass=b_only_pass,
        both_pass=both_pass,
        both_fail=both_fail,
        arm_a=arm_a or inferred_a,
        arm_b=arm_b or inferred_b,
    )


def classify_failure(trace: RunTrace | Mapping[str, object]) -> FailureCategory | None:
    """Classify a failed trace into one of the seven canonical failure categories.

    Returns ``None`` if ``trace`` passed.
    """
    rec = _normalize_trace_mapping(trace)
    if rec.get("passed") is True:
        return None

    explicit = rec.get("failure_category")
    if isinstance(explicit, str):
        norm = explicit.strip().lower()
        if norm in _FAILURE_CATEGORY_SET:
            return cast(FailureCategory, norm)

    # 1. Policy violation
    if rec.get("policy_violation") is True:
        return "policy_violation"
    routing = rec.get("routing")
    if isinstance(routing, Mapping) and routing.get("policy_violation") is True:
        return "policy_violation"

    # 2. Router miss
    if isinstance(routing, Mapping):
        r_recall = routing.get("routing_recall")
        if (
            isinstance(r_recall, int | float)
            and not isinstance(r_recall, bool)
            and float(r_recall) < 1.0
        ):
            return "router_miss"
    raw_expected = rec.get("expected_tools")
    raw_routed = rec.get("routed_tools")
    if (
        isinstance(raw_expected, list)
        and isinstance(raw_routed, list)
        and raw_expected
        and not {str(x) for x in raw_expected}.issubset({str(x) for x in raw_routed})
    ):
        return "router_miss"

    # 3. Parse error or empty response
    if rec.get("parse_error") is True:
        return "parse_or_empty"
    response_text = rec.get("response_text")
    if isinstance(response_text, str) and not response_text.strip():
        return "parse_or_empty"

    # 4. Tool-level comparison when expected/predicted tools are available
    raw_predicted = rec.get("predicted_tools")
    if isinstance(raw_expected, list) and isinstance(raw_predicted, list):
        exp_tools = [str(x) for x in raw_expected]
        pred_tools = [str(x) for x in raw_predicted]
        if not exp_tools and pred_tools:
            return "extra_tool"
        if exp_tools and not pred_tools:
            return "missing_tool"
        pred_counter = Counter(pred_tools)
        exp_counter = Counter(exp_tools)
        if pred_counter == exp_counter:
            return "bad_args"
        unexpected = set(pred_counter) - set(exp_counter)
        missing = set(exp_counter) - set(pred_counter)
        if len(pred_tools) > len(exp_tools) and not missing:
            return "extra_tool"
        if unexpected:
            return "wrong_tool"
        if len(pred_tools) < len(exp_tools):
            return "missing_tool"
        return "extra_tool"

    # 5. Fallback heuristic on error_detail if present
    detail = str(rec.get("error_detail", "")).lower()
    if "policy" in detail:
        return "policy_violation"
    if "router" in detail:
        return "router_miss"
    if "parse" in detail or "empty" in detail:
        return "parse_or_empty"
    if "wrong tool" in detail:
        return "wrong_tool"
    if "missing" in detail:
        return "missing_tool"
    if "extra" in detail or "abstention" in detail:
        return "extra_tool"
    return "bad_args"


@dataclass(frozen=True)
class FailureTaxonomySummary:
    """Aggregated failure taxonomy counts and rates for a single benchmark arm."""

    arm: str
    total_traces: int
    total_passed: int
    total_failures: int
    counts: dict[FailureCategory, int]
    rates_of_total: dict[FailureCategory, float]
    rates_of_failures: dict[FailureCategory, float]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "arm": self.arm,
            "total_traces": self.total_traces,
            "total_passed": self.total_passed,
            "total_failures": self.total_failures,
            "counts": dict(self.counts),
            "rates_of_total": dict(self.rates_of_total),
            "rates_of_failures": dict(self.rates_of_failures),
        }


def aggregate_failure_taxonomy(
    traces: Sequence[RunTrace | Mapping[str, object]],
) -> dict[str, FailureTaxonomySummary]:
    """Aggregate failure taxonomy counts and rates grouped by ``arm``."""
    if not traces:
        raise SchemaValidationError("traces", "must contain at least one trace")

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for item in traces:
        rec = _normalize_trace_mapping(item)
        raw_arm = rec.get("arm")
        arm_name = (
            str(raw_arm).strip() if raw_arm is not None and str(raw_arm).strip() else "default"
        )
        grouped[arm_name].append(rec)

    summaries: dict[str, FailureTaxonomySummary] = {}
    for arm_name in sorted(grouped):
        arm_traces = grouped[arm_name]
        counts: dict[FailureCategory, int] = dict.fromkeys(FAILURE_CATEGORIES, 0)
        total_passed = 0
        total_failures = 0
        for rec in arm_traces:
            category = classify_failure(rec)
            if category is None:
                total_passed += 1
            else:
                total_failures += 1
                counts[category] += 1

        total = len(arm_traces)
        rates_of_total: dict[FailureCategory, float] = {
            cat: counts[cat] / total for cat in FAILURE_CATEGORIES
        }
        rates_of_failures: dict[FailureCategory, float] = {
            cat: (counts[cat] / total_failures if total_failures > 0 else 0.0)
            for cat in FAILURE_CATEGORIES
        }
        summaries[arm_name] = FailureTaxonomySummary(
            arm=arm_name,
            total_traces=total,
            total_passed=total_passed,
            total_failures=total_failures,
            counts=counts,
            rates_of_total=rates_of_total,
            rates_of_failures=rates_of_failures,
        )
    return summaries


def _normalize_taxonomy_input(
    summaries: Mapping[str, FailureTaxonomySummary] | FailureTaxonomySummary,
) -> list[FailureTaxonomySummary]:
    if isinstance(summaries, FailureTaxonomySummary):
        return [summaries]
    return [summaries[key] for key in sorted(summaries)]


def _latex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def export_failure_taxonomy_markdown(
    summaries: Mapping[str, FailureTaxonomySummary] | FailureTaxonomySummary,
    *,
    show_percentages: bool = True,
) -> str:
    """Export failure taxonomy summaries as a GitHub-flavored Markdown table."""
    items = _normalize_taxonomy_input(summaries)
    headers = ["Arm", "Total", "Failures", *FAILURE_CATEGORIES]
    align = ["---", "---:", "---:", *("---:" for _ in FAILURE_CATEGORIES)]
    lines: list[str] = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for item in items:
        cells: list[str] = [f"`{item.arm}`", str(item.total_traces), str(item.total_failures)]
        for cat in FAILURE_CATEGORIES:
            count = item.counts[cat]
            if show_percentages:
                pct = item.rates_of_total[cat] * 100.0
                cells.append(f"{count} ({pct:.1f}%)")
            else:
                cells.append(str(count))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def export_failure_taxonomy_latex(
    summaries: Mapping[str, FailureTaxonomySummary] | FailureTaxonomySummary,
    *,
    caption: str = "Failure taxonomy across benchmark arms.",
    label: str = "tab:failure_taxonomy",
    show_percentages: bool = True,
) -> str:
    """Export failure taxonomy summaries as a publication-ready LaTeX ``booktabs`` table."""
    items = _normalize_taxonomy_input(summaries)
    col_spec = "l" + "r" * (2 + len(FAILURE_CATEGORIES))
    header_cells = ["Arm", "Total", "Failures", *(_latex_escape(cat) for cat in FAILURE_CATEGORIES)]

    lines: list[str] = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{_latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(header_cells) + r" \\",
        r"\midrule",
    ]
    for item in items:
        row: list[str] = [_latex_escape(item.arm), str(item.total_traces), str(item.total_failures)]
        for cat in FAILURE_CATEGORIES:
            count = item.counts[cat]
            if show_percentages:
                pct = item.rates_of_total[cat] * 100.0
                row.append(f"{count} ({pct:.1f}\\%)")
            else:
                row.append(str(count))
        lines.append(" & ".join(row) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"
