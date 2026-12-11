"""Reproducibility (NFR-01) and curated public fixture validation tests."""

from __future__ import annotations

from pathlib import Path

from skill_lora_bench.arm1 import run_arm1
from skill_lora_bench.corpus import compute_corpus_hash, load_eval_suite
from skill_lora_bench.inference import MockInferenceTransport
from skill_lora_bench.models import BenchmarkManifest, ModelRef, SkillDoc

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


def test_manifest_and_seed_replay_are_deterministic() -> None:
    skills = [
        SkillDoc(
            name="readme-authoring",
            description="Write project READMEs matching current state.",
            body="Include architecture table and current commands.",
            plugin="ops-docs",
            relative_path="ops-docs/SKILL.md",
            content_sha256="a" * 64,
        )
    ]
    eval_fixture = (
        Path(__file__).resolve().parent.parent / "data" / "evals" / "tickit_routing_suite.json"
    )
    cases = load_eval_suite(eval_fixture)
    assert len(cases) == 12

    corpus_hash = compute_corpus_hash(skills, cases)
    manifest = BenchmarkManifest(
        run_id="nfr01-replay",
        arm="full-prompt",
        model=ModelRef(model_id="Qwen/Qwen3-8B-Instruct", revision=VALID_SHA),
        seeds=(11, 29, 47),
        corpus_hash=corpus_hash,
    )
    roundtrip = BenchmarkManifest.from_dict(manifest.to_dict())
    assert roundtrip == manifest

    client = MockInferenceTransport()
    run_a = run_arm1(manifest, skills, cases, client)
    run_b = run_arm1(manifest, skills, cases, client)
    assert [item.to_dict() for item in run_a] == [item.to_dict() for item in run_b]
