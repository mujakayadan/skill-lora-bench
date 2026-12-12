"""End-to-end tests for CLI (prepare, distill, run, report) and multi-seed aggregation."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest

from skill_lora_bench.cli import main
from skill_lora_bench.metrics import aggregate_runs
from skill_lora_bench.models import RunTrace
from skill_lora_bench.report import write_report_artifacts

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


def _write_mini_corpus(base: Path) -> tuple[Path, Path]:
    skills_dir = base / "skills"
    (skills_dir / "ops-github" / "github-ci").mkdir(parents=True)
    (skills_dir / "ops-github" / "github-ci" / "SKILL.md").write_text(
        "---\nname: github-ci\ndescription: Inspect CI checks on pull requests.\n---\n"
        + ("Use github_pr_checks before merge. " * 40),
        encoding="utf-8",
    )
    (skills_dir / "ops-vercel" / "vercel-deploy").mkdir(parents=True)
    (skills_dir / "ops-vercel" / "vercel-deploy" / "SKILL.md").write_text(
        "---\nname: vercel-deploy\ndescription: Inspect Vercel deployment build logs.\n---\n"
        + ("Use vercel_deployment_build_logs to diagnose build errors. " * 40),
        encoding="utf-8",
    )
    eval_path = base / "evals.json"
    eval_path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "c-gh",
                        "prompt": "Inspect CI checks on pull requests",
                        "expected_skills": ["github-ci"],
                        "expected_tools": ["github_pr_checks"],
                        "checks": ["github_pr_checks"],
                    },
                    {
                        "id": "c-vc",
                        "prompt": "Inspect Vercel deployment build logs",
                        "expected_skills": ["vercel-deploy"],
                        "expected_tools": ["vercel_deployment_build_logs"],
                        "checks": ["vercel_deployment_build_logs"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    return skills_dir, eval_path


def test_cli_end_to_end_prepare_distill_run_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    skills_dir, eval_path = _write_mini_corpus(tmp_path)

    manifest_path = tmp_path / "out" / "manifest.json"
    rc_prepare = main(
        [
            "prepare",
            "--skills-dir",
            str(skills_dir),
            "--evals",
            str(eval_path),
            "--output",
            str(manifest_path),
            "--model-id",
            "Qwen/Qwen3-8B-Instruct",
            "--revision",
            VALID_SHA,
            "--json",
        ]
    )
    assert rc_prepare == 0
    prep_out = json.loads(capsys.readouterr().out)
    assert prep_out["num_skills"] == 2
    assert prep_out["num_cases"] == 2

    distill_dir = tmp_path / "distill"
    rc_distill = main(
        [
            "distill",
            "--skills-dir",
            str(skills_dir),
            "--evals",
            str(eval_path),
            "--model-id",
            "Qwen/Qwen3-8B-Instruct",
            "--revision",
            VALID_SHA,
            "--output-dir",
            str(distill_dir),
            "--mock",
            "--dry-run",
            "--seeds",
            "11,29,47",
            "--json",
        ]
    )
    assert rc_distill == 0
    distill_out = json.loads(capsys.readouterr().out)
    adapter_id = distill_out["adapter"]["adapter_id"]
    assert distill_out["dataset"]["num_samples"] == 6

    run_dir = tmp_path / "results"
    rc_run = main(
        [
            "run",
            "--skills-dir",
            str(skills_dir),
            "--evals",
            str(eval_path),
            "--arms",
            "1,2,3",
            "--seeds",
            "11,29,47",
            "--model-id",
            "Qwen/Qwen3-8B-Instruct",
            "--revision",
            VALID_SHA,
            "--adapter-id",
            adapter_id,
            "--mock",
            "--output-dir",
            str(run_dir),
            "--json",
        ]
    )
    assert rc_run == 0
    summary = json.loads(capsys.readouterr().out)
    assert set(summary["arms"].keys()) == {"full-prompt", "moe-prompt", "moe-lora-sft"}
    assert summary["deltas_vs_arm1"]["moe-prompt"]["input_token_reduction_pct"] > 0.0
    assert summary["deltas_vs_arm1"]["moe-lora-sft"]["input_token_reduction_pct"] > 0.0
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "report.md").is_file()

    report_dir = tmp_path / "report_only"
    rc_report = main(
        [
            "report",
            "--traces",
            str(run_dir / "traces.json"),
            "--output-dir",
            str(report_dir),
            "--fail-on-regression",
        ]
    )
    assert rc_report == 0
    md_stdout = capsys.readouterr().out
    assert "# Skill LoRA Bench Report" in md_stdout
    assert "full-prompt" in md_stdout
    assert "moe-lora-sft" in md_stdout


def test_report_fail_on_regression_returns_nonzero(tmp_path: Path) -> None:
    traces = [
        RunTrace(
            run_id="reg-test",
            arm="full-prompt",
            seed=11,
            case_id="c1",
            model_id="m",
            revision=VALID_SHA,
            input_tokens=100,
            output_tokens=20,
            ttft_ms=10.0,
            total_latency_ms=20.0,
            response_text="ok",
            passed=True,
        ),
        RunTrace(
            run_id="reg-test",
            arm="moe-lora-sft",
            seed=11,
            case_id="c1",
            model_id="adapter",
            revision=VALID_SHA,
            input_tokens=30,
            output_tokens=20,
            ttft_ms=5.0,
            total_latency_ms=15.0,
            response_text="bad",
            passed=False,
        ),
    ]
    traces_file = tmp_path / "traces.json"
    traces_file.write_text(json.dumps([item.to_dict() for item in traces]), encoding="utf-8")

    summary = aggregate_runs(traces)
    assert len(summary.regressions) == 1
    write_report_artifacts(summary, tmp_path / "artifacts")

    rc = main(
        [
            "report",
            "--traces",
            str(traces_file),
            "--output-dir",
            str(tmp_path / "artifacts"),
            "--fail-on-regression",
        ]
    )
    assert rc == 1


def test_python_module_entrypoint(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["skill_lora_bench", "--help"])
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("skill_lora_bench", run_name="__main__")
    assert exc_info.value.code == 0
    assert "skill-lora-bench" in capsys.readouterr().out


def test_cli_returns_exit_2_on_validation_error(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["prepare", "--skills-dir", "nonexistent-dir-xyz", "--evals", "x", "--output", "y"])
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_cli_six_arm_challenger_sweep_with_tool_schemas_and_dataset(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    skills_dir, eval_path = _write_mini_corpus(tmp_path)
    schemas_path = tmp_path / "schemas.json"
    schemas_path.write_text(
        json.dumps(
            {
                "tools": [
                    {
                        "name": "github_pr_checks",
                        "plugin": "ops-github",
                        "tier": "read",
                        "description": "Inspect CI checks on pull requests.",
                    },
                    {
                        "name": "vercel_deployment_build_logs",
                        "plugin": "ops-vercel",
                        "tier": "read",
                        "description": "Inspect Vercel deployment build logs.",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    rc_distill = main(
        [
            "distill",
            "--skills-dir",
            str(skills_dir),
            "--evals",
            str(eval_path),
            "--model-id",
            "Qwen/Qwen3-8B-Instruct",
            "--revision",
            VALID_SHA,
            "--tool-schemas",
            str(schemas_path),
            "--output-dir",
            str(tmp_path / "distill"),
            "--mock",
            "--dry-run",
            "--json",
        ]
    )
    assert rc_distill == 0
    distill_payload = json.loads(capsys.readouterr().out)
    adapter_id = distill_payload["adapter"]["adapter_id"]

    # Also test --dataset reuse path in distill.
    rc_reuse = main(
        [
            "distill",
            "--skills-dir",
            str(skills_dir),
            "--evals",
            str(eval_path),
            "--model-id",
            "Qwen/Qwen3-8B-Instruct",
            "--revision",
            VALID_SHA,
            "--dataset",
            str(tmp_path / "distill" / "trajectories.jsonl"),
            "--output-dir",
            str(tmp_path / "distill_reuse"),
            "--dry-run",
            "--json",
        ]
    )
    assert rc_reuse == 0
    _ = capsys.readouterr()

    out_dir = tmp_path / "six_arm_results"
    rc_run = main(
        [
            "run",
            "--skills-dir",
            str(skills_dir),
            "--evals",
            str(eval_path),
            "--tool-schemas",
            str(schemas_path),
            "--arms",
            "1,1b,2,3,3b,4",
            "--seeds",
            "11,29",
            "--model-id",
            "Qwen/Qwen3-8B-Instruct",
            "--revision",
            VALID_SHA,
            "--adapter-id",
            adapter_id,
            "--rl-adapter-id",
            adapter_id,
            "--mock",
            "--output-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert rc_run == 0
    summary = json.loads(capsys.readouterr().out)
    assert set(summary["arms"].keys()) == {
        "full-prompt",
        "rag-bm25",
        "moe-prompt",
        "moe-lora-sft",
        "moe-lora-hybrid",
        "moe-lora-rl",
    }
    assert summary["deltas_arm4_vs_arm3"]["baseline_arm"] == "moe-lora-hybrid"
    assert (out_dir / "report.md").is_file()
