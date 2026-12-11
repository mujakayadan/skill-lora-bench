"""End-to-end 4-arm comparative benchmark tests (including Arm 4 moe-lora-rl)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skill_lora_bench.arm4 import run_arm4
from skill_lora_bench.cli import main
from skill_lora_bench.inference import MockInferenceTransport
from skill_lora_bench.models import BenchmarkManifest, ModelRef, SchemaValidationError
from skill_lora_bench.router_client import MockRouterClient

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


def _write_corpus(base: Path) -> tuple[Path, Path]:
    skills_dir = base / "skills"
    (skills_dir / "ops-github" / "github-ci").mkdir(parents=True)
    (skills_dir / "ops-github" / "github-ci" / "SKILL.md").write_text(
        "---\nname: github-ci\ndescription: Triage CI checks.\n---\n"
        + ("Check github_pr_checks logs. " * 40),
        encoding="utf-8",
    )
    (skills_dir / "ops-vercel" / "vercel-deploy").mkdir(parents=True)
    (skills_dir / "ops-vercel" / "vercel-deploy" / "SKILL.md").write_text(
        "---\nname: vercel-deploy\ndescription: Inspect Vercel build logs.\n---\n"
        + ("Inspect vercel_deployment_build_logs. " * 40),
        encoding="utf-8",
    )
    eval_path = base / "evals.json"
    eval_path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "c-gh",
                        "prompt": "Triage GitHub CI checks",
                        "expected_skills": ["github-ci"],
                        "expected_tools": ["github_pr_checks"],
                        "checks": ["github_pr_checks"],
                    },
                    {
                        "id": "c-vc",
                        "prompt": "Inspect Vercel build logs",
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


def test_four_arm_cli_and_rl_train_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    skills_dir, eval_path = _write_corpus(tmp_path)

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
            str(tmp_path / "distill"),
            "--mock",
            "--dry-run",
            "--seeds",
            "11,29,47",
            "--json",
        ]
    )
    assert rc_distill == 0
    sft_meta = json.loads(capsys.readouterr().out)["adapter"]

    rc_rl = main(
        [
            "rl-train",
            "--skills-dir",
            str(skills_dir),
            "--evals",
            str(eval_path),
            "--sft-adapter-dir",
            sft_meta["adapter_dir"],
            "--model-id",
            "Qwen/Qwen3-8B-Instruct",
            "--revision",
            VALID_SHA,
            "--output-dir",
            str(tmp_path / "rl_adapters"),
            "--dry-run",
            "--json",
        ]
    )
    assert rc_rl == 0
    rl_meta = json.loads(capsys.readouterr().out)

    results_dir = tmp_path / "results_4arm"
    rc_run = main(
        [
            "run",
            "--skills-dir",
            str(skills_dir),
            "--evals",
            str(eval_path),
            "--arms",
            "1,2,3,4",
            "--seeds",
            "11,29,47",
            "--model-id",
            "Qwen/Qwen3-8B-Instruct",
            "--revision",
            VALID_SHA,
            "--adapter-id",
            sft_meta["adapter_id"],
            "--rl-adapter-id",
            rl_meta["adapter_id"],
            "--max-turns",
            "3",
            "--max-worker-summary-chars",
            "160",
            "--mock",
            "--output-dir",
            str(results_dir),
            "--json",
        ]
    )
    assert rc_run == 0
    summary = json.loads(capsys.readouterr().out)
    assert set(summary["arms"].keys()) == {
        "full-prompt",
        "moe-prompt",
        "moe-lora-sft",
        "moe-lora-rl",
    }
    assert summary["arms"]["moe-lora-rl"]["exploration_diversity_mean"] >= 1.0
    assert summary["deltas_arm4_vs_arm3"] is not None
    assert summary["deltas_arm4_vs_arm3"]["arm"] == "moe-lora-rl"
    assert summary["deltas_arm4_vs_arm3"]["baseline_arm"] == "moe-lora-sft"

    report_md = (results_dir / "report.md").read_text(encoding="utf-8")
    assert "Arm 4 (`moe-lora-rl`) vs. Arm 3 (`moe-lora-sft`)" in report_md
    assert "moe-lora-rl" in report_md


def test_run_arm4_requires_adapter_id() -> None:
    manifest = BenchmarkManifest(
        run_id="bad-arm4",
        arm="moe-lora-rl",
        model=ModelRef(model_id="Qwen/Qwen3-8B-Instruct", revision=VALID_SHA),
        seeds=(11,),
        corpus_hash="f" * 64,
    )
    with pytest.raises(SchemaValidationError, match="adapter_id"):
        run_arm4(manifest, (), (), MockRouterClient(), MockInferenceTransport())


def test_run_arm4_accepts_explicit_baked_skills() -> None:
    manifest = BenchmarkManifest(
        run_id="arm4-unbaked",
        arm="moe-lora-rl",
        model=ModelRef(
            model_id="Qwen/Qwen3-8B-Instruct",
            revision=VALID_SHA,
            adapter_id="skill-lora-rl-123",
        ),
        seeds=(11,),
        corpus_hash="f" * 64,
    )
    traces = run_arm4(
        manifest,
        (),
        (),
        MockRouterClient(),
        MockInferenceTransport(handler=lambda req: f"[{req.model}] ok"),
        baked_skills=("github-ci",),
    )
    assert traces == []
