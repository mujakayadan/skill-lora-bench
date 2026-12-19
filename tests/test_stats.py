"""Offline deterministic unit tests for statistical rigor utilities."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skill_lora_bench.bfcl import load_bfcl_cases, run_bfcl_eval
from skill_lora_bench.inference import MockInferenceTransport
from skill_lora_bench.models import RoutingMetrics, RunTrace, SchemaValidationError
from skill_lora_bench.stats import (
    FAILURE_CATEGORIES,
    aggregate_failure_taxonomy,
    classify_failure,
    exact_mcnemar_test,
    export_failure_taxonomy_latex,
    export_failure_taxonomy_markdown,
    load_trace_records,
    paired_mcnemar_from_traces,
    stratified_bootstrap_ci,
    summarize_traces_bootstrap,
)


def test_stratified_bootstrap_ci_determinism_and_stratification() -> None:
    # Two strata with zero within-stratum variance: stratified bootstrap must yield exact CI!
    zero_within = {
        "easy": [1.0, 1.0, 1.0, 1.0],
        "hard": [0.0, 0.0, 0.0, 0.0],
    }
    ci_zero = stratified_bootstrap_ci(zero_within, n_resamples=2_000, seed=123, metric="pass_rate")
    assert ci_zero.estimate == 0.5
    assert ci_zero.ci_low == 0.5
    assert ci_zero.ci_high == 0.5
    assert ci_zero.n_strata == 2
    assert ci_zero.n_samples == 8

    # Non-trivial strata: deterministic across repeated calls with default 10,000 resamples
    mixed = {
        "multiple": [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        "parallel": [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
    }
    ci_a = stratified_bootstrap_ci(mixed, seed=42, metric="pass_rate")
    ci_b = stratified_bootstrap_ci(mixed, seed=42, metric="pass_rate")
    assert ci_a == ci_b
    assert ci_a.n_resamples == 10_000
    assert ci_a.confidence_level == 0.95
    assert 0.0 <= ci_a.ci_low < ci_a.estimate < ci_a.ci_high <= 1.0


def test_summarize_traces_bootstrap_all_metrics() -> None:
    traces: list[dict[str, object]] = [
        {
            "arm": "moe-lora-hybrid",
            "case_id": f"multiple_{i}",
            "category": "multiple",
            "seed": 0,
            "passed": i % 2 == 0,
            "tool_f1": 1.0 if i % 2 == 0 else 0.5,
            "input_tokens": 200 + i * 10,
            "ttft_ms": 12.0 + i * 1.5,
        }
        for i in range(10)
    ] + [
        {
            "arm": "moe-lora-hybrid",
            "case_id": f"parallel_{i}",
            "category": "parallel",
            "seed": 0,
            "passed": i < 8,
            "tool_f1": 1.0 if i < 8 else 0.0,
            "input_tokens": 300 + i * 5,
            "ttft_ms": 18.0 + i * 0.5,
        }
        for i in range(10)
    ]

    summary = summarize_traces_bootstrap(traces, stratify_by="category", n_resamples=1_000, seed=7)
    assert set(summary.keys()) == {"pass_rate", "f1", "input_tokens", "ttft_ms"}
    for name, ci in summary.items():
        assert ci.metric == name
        assert ci.n_strata == 2
        assert ci.n_samples == 20
        assert ci.ci_low <= ci.estimate <= ci.ci_high


def test_exact_mcnemar_known_p_values_and_large_n() -> None:
    # No discordant pairs -> p = 1.0
    r0 = exact_mcnemar_test(0, 0, both_pass=10, both_fail=5)
    assert r0.p_value == 1.0
    assert r0.significant_at_05 is False

    # Symmetric discordant pairs -> p = 1.0
    r_sym = exact_mcnemar_test(5, 5, both_pass=20, both_fail=2)
    assert r_sym.p_value == 1.0

    # b=0, c=10 -> exact two-sided p = 2 * (1 / 2^10) = 2 / 1024
    r_10 = exact_mcnemar_test(0, 10, both_pass=15, both_fail=5)
    assert pytest.approx(r_10.p_value, rel=1e-12) == 2.0 / 1024.0
    assert r_10.significant_at_05 is True
    assert r_10.n_pairs == 30
    assert pytest.approx(r_10.pass_rate_a) == 15 / 30
    assert pytest.approx(r_10.pass_rate_b) == 25 / 30
    assert pytest.approx(r_10.pass_rate_diff) == 10 / 30

    # b=1, c=9 -> exact two-sided p = 2 * (C(10,0) + C(10,1)) / 2^10 = 22 / 1024
    r_19 = exact_mcnemar_test(1, 9, both_pass=10, both_fail=10)
    assert pytest.approx(r_19.p_value, rel=1e-12) == 22.0 / 1024.0
    assert r_19.significant_at_05 is True

    # Large n > 1000 exercises overflow-safe log-space path
    r_large = exact_mcnemar_test(500, 600, both_pass=200, both_fail=100)
    assert 0.0 < r_large.p_value < 0.01
    assert r_large.significant_at_05 is True


def test_paired_mcnemar_from_traces_and_errors() -> None:
    traces_a = [
        {"arm": "full-prompt", "case_id": f"c{i}", "seed": seed, "passed": i < 2}
        for seed in (0, 1)
        for i in range(8)
    ]
    traces_b = [
        {"arm": "moe-lora-rl", "case_id": f"c{i}", "seed": seed, "passed": i < 7}
        for seed in (0, 1)
        for i in range(8)
    ]

    res = paired_mcnemar_from_traces(traces_a, traces_b, require_exact_pairs=True)
    assert res.arm_a == "full-prompt"
    assert res.arm_b == "moe-lora-rl"
    assert res.n_pairs == 16
    assert res.both_pass == 4
    assert res.a_only_pass == 0
    assert res.b_only_pass == 10
    assert res.both_fail == 2
    assert pytest.approx(res.p_value, rel=1e-12) == 2.0 / 1024.0
    assert res.significant_at_05 is True

    # Duplicate (case_id, seed) should raise
    with pytest.raises(SchemaValidationError):
        paired_mcnemar_from_traces([*traces_a, traces_a[0]], traces_b)

    # Mismatched keys with require_exact_pairs=True should raise
    with pytest.raises(SchemaValidationError):
        paired_mcnemar_from_traces(traces_a[:-1], traces_b, require_exact_pairs=True)


def test_failure_taxonomy_and_markdown_latex_exports() -> None:
    # Mix of explicit failure_category, inferred dict traces, and RunTrace objects
    run_trace_router_miss = RunTrace(
        run_id="r1",
        arm="moe-prompt",
        seed=0,
        case_id="c_rm",
        model_id="m",
        revision="rev",
        input_tokens=100,
        output_tokens=20,
        ttft_ms=10.0,
        total_latency_ms=30.0,
        response_text="no tool",
        passed=False,
        routing=RoutingMetrics(
            selected_experts=("e1",),
            selected_tools=("wrong",),
            routing_precision=0.0,
            routing_recall=0.0,
            routing_f1=0.0,
            router_latency_ms=1.2,
            policy_violation=False,
        ),
    )
    run_trace_policy = RunTrace(
        run_id="r1",
        arm="moe-prompt",
        seed=0,
        case_id="c_pol",
        model_id="m",
        revision="rev",
        input_tokens=100,
        output_tokens=20,
        ttft_ms=10.0,
        total_latency_ms=30.0,
        response_text="blocked",
        passed=False,
        routing=RoutingMetrics(
            selected_experts=("e1",),
            selected_tools=("t1",),
            routing_precision=1.0,
            routing_recall=1.0,
            routing_f1=1.0,
            router_latency_ms=1.0,
            policy_violation=True,
        ),
    )

    records: list[RunTrace | dict[str, object]] = [
        {"arm": "full-prompt", "passed": True},
        {"arm": "full-prompt", "passed": False, "expected_tools": ["a"], "predicted_tools": ["b"]},
        {
            "arm": "full-prompt",
            "passed": False,
            "expected_tools": ["a", "b"],
            "predicted_tools": ["a"],
        },
        {
            "arm": "full-prompt",
            "passed": False,
            "expected_tools": ["a"],
            "predicted_tools": ["a", "b"],
        },
        {"arm": "full-prompt", "passed": False, "expected_tools": ["a"], "predicted_tools": ["a"]},
        {"arm": "full-prompt", "passed": False, "response_text": "   "},
        run_trace_router_miss,
        run_trace_policy,
    ]

    assert classify_failure(records[0]) is None
    assert classify_failure(records[1]) == "wrong_tool"
    assert classify_failure(records[2]) == "missing_tool"
    assert classify_failure(records[3]) == "extra_tool"
    assert classify_failure(records[4]) == "bad_args"
    assert classify_failure(records[5]) == "parse_or_empty"
    assert classify_failure(run_trace_router_miss) == "router_miss"
    assert classify_failure(run_trace_policy) == "policy_violation"

    summaries = aggregate_failure_taxonomy(records)
    assert set(summaries.keys()) == {"full-prompt", "moe-prompt"}

    fp = summaries["full-prompt"]
    assert fp.total_traces == 6
    assert fp.total_passed == 1
    assert fp.total_failures == 5
    assert fp.counts == {
        "wrong_tool": 1,
        "missing_tool": 1,
        "extra_tool": 1,
        "bad_args": 1,
        "policy_violation": 0,
        "router_miss": 0,
        "parse_or_empty": 1,
    }

    mp = summaries["moe-prompt"]
    assert mp.counts["router_miss"] == 1
    assert mp.counts["policy_violation"] == 1

    md = export_failure_taxonomy_markdown(summaries)
    for cat in FAILURE_CATEGORIES:
        assert cat in md
    assert "`full-prompt`" in md
    assert "`moe-prompt`" in md

    latex = export_failure_taxonomy_latex(summaries)
    assert r"\begin{table}[t]" in latex
    assert r"\toprule" in latex
    assert r"\bottomrule" in latex
    assert r"wrong\_tool" in latex
    assert r"parse\_or\_empty" in latex
    assert r"\%" in latex


def test_load_trace_records_and_bfcl_end_to_end(tmp_path: Path) -> None:
    # Build a small BFCL JSONL fixture and run two arms through run_bfcl_eval -> stats.py
    fixture = [
        {
            "id": "multiple_0",
            "question": [[{"role": "user", "content": "Get weather in Tokyo."}]],
            "function": [
                {
                    "name": "get_weather",
                    "description": "Weather lookup",
                    "parameters": {"type": "dict", "properties": {"location": {"type": "string"}}},
                }
            ],
            "ground_truth": [{"get_weather": {"location": ["Tokyo"]}}],
        },
        {
            "id": "irrelevance_0",
            "question": [[{"role": "user", "content": "Tell me a joke."}]],
            "function": [
                {
                    "name": "get_weather",
                    "description": "Weather lookup",
                    "parameters": {"type": "dict", "properties": {"location": {"type": "string"}}},
                }
            ],
            "ground_truth": [],
        },
    ]
    bfcl_file = tmp_path / "mini_bfcl.jsonl"
    bfcl_file.write_text("\n".join(json.dumps(x) for x in fixture) + "\n", encoding="utf-8")
    cases = load_bfcl_cases(bfcl_file)

    arm_a_dir = tmp_path / "arm_a"
    arm_b_dir = tmp_path / "arm_b"

    client_a = MockInferenceTransport(
        handler=lambda req: (
            "get_weather(location='Tokyo')"
            if "Tokyo" in req.user_prompt
            else "get_weather(location='Joke')"
        )
    )
    client_b = MockInferenceTransport(
        handler=lambda req: "get_weather(location='Tokyo')" if "Tokyo" in req.user_prompt else "[]"
    )

    run_bfcl_eval(
        cases, client_a, model="mock", seeds=(0, 1), arm="full-prompt", output_dir=arm_a_dir
    )
    run_bfcl_eval(
        cases, client_b, model="mock", seeds=(0, 1), arm="moe-lora-hybrid", output_dir=arm_b_dir
    )

    rec_a_jsonl = load_trace_records(arm_a_dir / "bfcl_traces.jsonl")
    rec_b_json = load_trace_records(arm_b_dir / "bfcl_results.json")
    assert len(rec_a_jsonl) == 4
    assert len(rec_b_json) == 4

    mc = paired_mcnemar_from_traces(rec_a_jsonl, rec_b_json, require_exact_pairs=True)
    assert mc.n_pairs == 4
    assert mc.a_only_pass == 0
    assert mc.b_only_pass == 2

    boot = summarize_traces_bootstrap(rec_b_json, n_resamples=500, seed=42)
    assert boot["pass_rate"].estimate == 1.0

    tax = aggregate_failure_taxonomy(rec_a_jsonl + rec_b_json)
    assert tax["full-prompt"].counts["extra_tool"] == 2
    assert tax["moe-lora-hybrid"].total_failures == 0
