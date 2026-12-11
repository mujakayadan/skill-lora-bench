"""Unit tests for models and deterministic corpus/eval loaders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from skill_lora_bench.corpus import (
    compute_corpus_hash,
    load_eval_suite,
    load_skill_corpus,
)
from skill_lora_bench.models import (
    BenchmarkManifest,
    EvalCase,
    ModelRef,
    RoutingMetrics,
    RunTrace,
    SchemaValidationError,
    SkillDoc,
    to_json,
)

PINNED_SHA = "0123456789abcdef0123456789abcdef01234567"


def _write_skill(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_load_skill_corpus_multi_plugin_and_deterministic_order(tmp_path: Path) -> None:
    root_a = tmp_path / "run_a"
    _write_skill(
        root_a / "zebra-plugin" / "skills" / "deploy" / "SKILL.md",
        "---\n"
        "name: deploy-app\n"
        "description: Deploy an application safely.\n"
        "tags: [deploy, prod]\n"
        "---\n\n"
        "# Deploy\nRun checks first.\n",
    )
    _write_skill(
        root_a / "alpha-plugin" / "skills" / "lint" / "SKILL.md",
        "---\n"
        'name: "lint-code"\n'
        "description: >\n"
        "  Lint Python modules\n"
        "  with Ruff.\n"
        "tags:\n"
        "  - python\n"
        "  - quality\n"
        "---\n\n"
        "# Lint\nRun ruff.\n",
    )
    _write_skill(
        root_a / "misc" / "override" / "SKILL.md",
        "---\n"
        "name: custom-check\n"
        "description: Custom check skill.\n"
        "plugin: alpha-plugin\n"
        "---\n"
        "Body text.\n",
    )

    root_b = tmp_path / "run_b"
    _write_skill(
        root_b / "misc" / "override" / "SKILL.md",
        "---\n"
        "name: custom-check\n"
        "description: Custom check skill.\n"
        "plugin: alpha-plugin\n"
        "---\n"
        "Body text.\n",
    )
    _write_skill(
        root_b / "alpha-plugin" / "skills" / "lint" / "SKILL.md",
        "---\n"
        'name: "lint-code"\n'
        "description: >\n"
        "  Lint Python modules\n"
        "  with Ruff.\n"
        "tags:\n"
        "  - python\n"
        "  - quality\n"
        "---\n\n"
        "# Lint\nRun ruff.\n",
    )
    _write_skill(
        root_b / "zebra-plugin" / "skills" / "deploy" / "SKILL.md",
        "---\n"
        "name: deploy-app\n"
        "description: Deploy an application safely.\n"
        "tags: [deploy, prod]\n"
        "---\n\n"
        "# Deploy\nRun checks first.\n",
    )

    docs_a = load_skill_corpus(root_a)
    docs_b = load_skill_corpus(root_b)

    assert [(d.plugin, d.name) for d in docs_a] == [
        ("alpha-plugin", "custom-check"),
        ("alpha-plugin", "lint-code"),
        ("zebra-plugin", "deploy-app"),
    ]
    assert docs_a == docs_b
    assert docs_a[1].description == "Lint Python modules with Ruff."
    assert docs_a[1].tags == ("python", "quality")
    assert docs_a[2].tags == ("deploy", "prod")
    assert docs_a[2].relative_path == "zebra-plugin/skills/deploy/SKILL.md"
    assert len(docs_a[0].content_sha256) == 64


def test_load_skill_corpus_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(SchemaValidationError) as missing_root_err:
        load_skill_corpus(tmp_path / "does-not-exist")
    assert missing_root_err.value.field == "root"

    no_frontmatter = tmp_path / "no_fm"
    _write_skill(no_frontmatter / "p1" / "SKILL.md", "# Just markdown\n")
    with pytest.raises(SchemaValidationError):
        load_skill_corpus(no_frontmatter)

    unclosed = tmp_path / "unclosed"
    _write_skill(unclosed / "p1" / "SKILL.md", "---\nname: broken\n")
    with pytest.raises(SchemaValidationError):
        load_skill_corpus(unclosed)

    missing_desc = tmp_path / "missing_desc"
    _write_skill(missing_desc / "p1" / "SKILL.md", "---\nname: only-name\n---\nBody\n")
    with pytest.raises(SchemaValidationError) as desc_err:
        load_skill_corpus(missing_desc)
    assert desc_err.value.field.endswith(".description")

    duplicate_names = tmp_path / "dupes"
    _write_skill(
        duplicate_names / "p1" / "a" / "SKILL.md",
        "---\nname: same-skill\ndescription: First.\n---\n",
    )
    _write_skill(
        duplicate_names / "p2" / "b" / "SKILL.md",
        "---\nname: same-skill\ndescription: Second.\n---\n",
    )
    with pytest.raises(SchemaValidationError) as dupe_err:
        load_skill_corpus(duplicate_names)
    assert "duplicate skill name" in dupe_err.value.message


def test_load_eval_suite_formats_and_sorting(tmp_path: Path) -> None:
    case_b = {
        "id": "case-02",
        "prompt": "Run tests and lint.",
        "expected_skills": ["lint-code"],
        "expected_tools": ["run_tests"],
        "reference_answer": "All checks passed",
        "checks": ["passed"],
        "metadata": {"domain": "ci"},
    }
    case_a = {
        "case_id": "case-01",
        "prompt": "Open a pull request.",
        "expected_skills": ["github-pr"],
        "expected_tools": ["create_pr"],
    }

    list_path = tmp_path / "list.json"
    list_path.write_text(json.dumps([case_b, case_a]), encoding="utf-8")

    wrapped_path = tmp_path / "wrapped.json"
    wrapped_path.write_text(json.dumps({"cases": [case_b, case_a]}), encoding="utf-8")

    jsonl_path = tmp_path / "suite.jsonl"
    jsonl_path.write_text(
        f"{json.dumps(case_b)}\n\n{json.dumps(case_a)}\n",
        encoding="utf-8",
    )

    from_list = load_eval_suite(list_path)
    from_wrapped = load_eval_suite(wrapped_path)
    from_jsonl = load_eval_suite(jsonl_path)

    assert from_list == from_wrapped == from_jsonl
    assert [c.case_id for c in from_list] == ["case-01", "case-02"]
    assert from_list[1].metadata == {"domain": "ci"}
    assert from_list[1].checks == ("passed",)


def test_load_eval_suite_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(SchemaValidationError):
        load_eval_suite(tmp_path / "missing.json")

    bad_ext = tmp_path / "suite.txt"
    bad_ext.write_text("[]", encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        load_eval_suite(bad_ext)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        load_eval_suite(bad_json)

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"case_id": "c1"}\n{broken\n', encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        load_eval_suite(bad_jsonl)

    bad_types = tmp_path / "bad_types.json"
    bad_types.write_text(
        json.dumps(
            [
                {
                    "case_id": "c1",
                    "prompt": "Check",
                    "expected_skills": "not-a-list",
                    "expected_tools": [],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(SchemaValidationError) as type_err:
        load_eval_suite(bad_types)
    assert type_err.value.field == "eval_case.expected_skills"

    dupe_ids = tmp_path / "dupes.json"
    item = {
        "case_id": "c1",
        "prompt": "Check",
        "expected_skills": [],
        "expected_tools": [],
    }
    dupe_ids.write_text(json.dumps([item, item]), encoding="utf-8")
    with pytest.raises(SchemaValidationError) as dupe_err:
        load_eval_suite(dupe_ids)
    assert dupe_err.value.field == "case_id"


def test_compute_corpus_hash_determinism() -> None:
    s1 = SkillDoc(
        name="s1",
        description="Skill one",
        body="Body one",
        plugin="p1",
        relative_path="p1/s1/SKILL.md",
        content_sha256="a" * 64,
        tags=("t1",),
    )
    s2 = SkillDoc(
        name="s2",
        description="Skill two",
        body="Body two",
        plugin="p2",
        relative_path="p2/s2/SKILL.md",
        content_sha256="b" * 64,
    )
    c1 = EvalCase(
        case_id="c1",
        prompt="Do one",
        expected_skills=("s1",),
        expected_tools=("tool1",),
    )
    c2 = EvalCase(
        case_id="c2",
        prompt="Do two",
        expected_skills=("s2",),
        expected_tools=("tool2",),
        metadata={"b": "2", "a": "1"},
    )

    h1 = compute_corpus_hash([s1, s2], [c1, c2])
    h2 = compute_corpus_hash([s2, s1], [c2, c1])
    h3 = compute_corpus_hash([s1], [c1, c2])

    assert h1 == h2
    assert len(h1) == 64
    assert h1 != h3


def test_skill_corpus_edge_cases_and_malformed_frontmatter(tmp_path: Path) -> None:
    single_root = tmp_path / "solo-plugin"
    _write_skill(
        single_root / "SKILL.md",
        "---\n# comment line\n\nname: solo\ndescription: Solo skill.\ntags: []\n---\nBody\n",
    )
    solo_docs = load_skill_corpus(single_root)
    assert len(solo_docs) == 1
    assert solo_docs[0].plugin == "solo-plugin"
    assert solo_docs[0].tags == ()

    comma_tags = tmp_path / "comma_tags"
    _write_skill(
        comma_tags / "p1" / "SKILL.md",
        "---\nname: ctag\ndescription: Comma tags.\ntags: alpha, beta\n---\n",
    )
    assert load_skill_corpus(comma_tags)[0].tags == ("alpha", "beta")

    for dirname, content in [
        ("bad_line", "---\nno_colon_here\n---\n"),
        ("bad_key", "---\nbad key: val\n---\n"),
        ("empty_inline", "---\nname: x\ndescription: y\ntags: [a, ]\n---\n"),
        ("empty_list_item", "---\nname: x\ndescription: y\ntags:\n  - \n---\n"),
        ("tuple_plugin", "---\nname: x\ndescription: y\nplugin: [a, b]\n---\n"),
    ]:
        bad_dir = tmp_path / dirname
        _write_skill(bad_dir / "p1" / "SKILL.md", content)
        with pytest.raises(SchemaValidationError):
            load_skill_corpus(bad_dir)


def test_eval_suite_edge_cases(tmp_path: Path) -> None:
    missing_cases_key = tmp_path / "no_cases.json"
    missing_cases_key.write_text('{"other": []}', encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        load_eval_suite(missing_cases_key)

    non_list_cases = tmp_path / "non_list_cases.json"
    non_list_cases.write_text('{"cases": {}}', encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        load_eval_suite(non_list_cases)

    scalar_json = tmp_path / "scalar.json"
    scalar_json.write_text("123", encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        load_eval_suite(scalar_json)

    non_obj_item = tmp_path / "non_obj.json"
    non_obj_item.write_text('["not-an-object"]', encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        load_eval_suite(non_obj_item)


def test_models_roundtrip_and_strict_validation() -> None:
    model = ModelRef(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        revision=PINNED_SHA,
        is_local=False,
        adapter_id="skill-lora-v1",
    )
    manifest = BenchmarkManifest(
        run_id="run-001",
        arm="moe-prompt",
        model=model,
        seeds=(11, 29, 47),
        corpus_hash="c" * 64,
    )
    routing = RoutingMetrics(
        selected_experts=("alpha-plugin",),
        selected_tools=("lint",),
        routing_precision=1.0,
        routing_recall=0.5,
        routing_f1=2.0 / 3.0,
        router_latency_ms=12.5,
    )
    trace = RunTrace(
        run_id="run-001",
        arm="moe-prompt",
        seed=11,
        case_id="case-01",
        model_id=model.model_id,
        revision=model.revision,
        input_tokens=120,
        output_tokens=45,
        ttft_ms=18.2,
        total_latency_ms=85.0,
        response_text="ok",
        passed=True,
        routing=routing,
        system_prompt_sha256="d" * 64,
    )

    assert ModelRef.from_dict(model.to_dict()) == model
    assert BenchmarkManifest.from_dict(manifest.to_dict()) == manifest
    assert RoutingMetrics.from_dict(routing.to_dict()) == routing
    assert RunTrace.from_dict(trace.to_dict()) == trace
    assert '"arm": "moe-prompt"' in to_json(trace)

    bad_manifest = manifest.to_dict()
    bad_manifest["seeds"] = [True]
    with pytest.raises(SchemaValidationError) as bool_seed_err:
        BenchmarkManifest.from_dict(bad_manifest)
    assert bool_seed_err.value.field == "manifest.seeds[0]"

    bad_arm = manifest.to_dict()
    bad_arm["arm"] = "unknown-arm"
    with pytest.raises(SchemaValidationError) as arm_err:
        BenchmarkManifest.from_dict(bad_arm)
    assert arm_err.value.field == "manifest.arm"

    # SkillDoc roundtrip + EvalCase id/case_id validation
    skill = SkillDoc(
        name="lint",
        description="Lint code",
        body="Run ruff",
        plugin="core",
        relative_path="core/lint/SKILL.md",
        content_sha256="e" * 64,
        tags=("python",),
    )
    assert SkillDoc.from_dict(skill.to_dict()) == skill
    assert '"name": "lint"' in to_json([skill])

    case = EvalCase(
        case_id="c-1",
        prompt="Run lint",
        expected_skills=("lint",),
        expected_tools=("ruff",),
        reference_answer="ok",
        checks=("ok",),
        metadata={"k": "v"},
    )
    assert EvalCase.from_dict(case.to_dict()) == case

    non_mapping: Any = "not-a-mapping"
    with pytest.raises(SchemaValidationError):
        ModelRef.from_dict(non_mapping)

    with pytest.raises(SchemaValidationError):
        ModelRef.from_dict({"model_id": "", "revision": PINNED_SHA})

    with pytest.raises(SchemaValidationError):
        ModelRef.from_dict({"model_id": "m", "revision": 123})

    with pytest.raises(SchemaValidationError):
        ModelRef.from_dict({"model_id": "m", "revision": PINNED_SHA, "is_local": "yes"})

    with pytest.raises(SchemaValidationError):
        ModelRef.from_dict({"model_id": "m", "revision": PINNED_SHA, "adapter_id": "   "})

    with pytest.raises(SchemaValidationError):
        ModelRef.from_dict({"model_id": "m", "revision": PINNED_SHA, "adapter_id": 42})

    with pytest.raises(SchemaValidationError):
        EvalCase.from_dict({"prompt": "p", "expected_skills": [], "expected_tools": []})

    with pytest.raises(SchemaValidationError):
        EvalCase.from_dict(
            {
                "case_id": "c1",
                "id": "c2",
                "prompt": "p",
                "expected_skills": [],
                "expected_tools": [],
            }
        )

    with pytest.raises(SchemaValidationError):
        EvalCase.from_dict(
            {
                "case_id": "c1",
                "prompt": "p",
                "expected_skills": [""],
                "expected_tools": [],
            }
        )

    with pytest.raises(SchemaValidationError):
        EvalCase.from_dict(
            {
                "case_id": "c1",
                "prompt": "p",
                "expected_skills": [1],
                "expected_tools": [],
            }
        )

    with pytest.raises(SchemaValidationError):
        EvalCase.from_dict(
            {
                "case_id": "c1",
                "prompt": "p",
                "expected_skills": [],
                "expected_tools": [],
                "reference_answer": 5,
            }
        )

    with pytest.raises(SchemaValidationError):
        EvalCase.from_dict(
            {
                "case_id": "c1",
                "prompt": "p",
                "expected_skills": [],
                "expected_tools": [],
                "metadata": {"k": 1},
            }
        )

    with pytest.raises(SchemaValidationError):
        BenchmarkManifest.from_dict(
            {
                "run_id": "r1",
                "arm": "full-prompt",
                "model": model.to_dict(),
                "seeds": [],
                "corpus_hash": "a" * 64,
            }
        )

    with pytest.raises(SchemaValidationError):
        BenchmarkManifest.from_dict(
            {
                "run_id": "r1",
                "arm": "full-prompt",
                "model": model.to_dict(),
                "seeds": [11],
                "corpus_hash": "a" * 64,
                "router_threshold": 1.5,
            }
        )

    with pytest.raises(SchemaValidationError):
        BenchmarkManifest.from_dict(
            {
                "run_id": "r1",
                "arm": "full-prompt",
                "model": model.to_dict(),
                "seeds": [11],
                "corpus_hash": "a" * 64,
                "max_tokens": 0,
            }
        )

    with pytest.raises(SchemaValidationError):
        RoutingMetrics.from_dict(
            {
                "selected_experts": [],
                "selected_tools": [],
                "routing_precision": True,
                "routing_recall": 1.0,
                "routing_f1": 1.0,
                "router_latency_ms": 1.0,
            }
        )

    trace_no_routing = RunTrace.from_dict(
        {
            "run_id": "r1",
            "arm": "full-prompt",
            "seed": 11,
            "case_id": "c1",
            "model_id": "m",
            "revision": PINNED_SHA,
            "input_tokens": 10,
            "output_tokens": 5,
            "ttft_ms": 1.0,
            "total_latency_ms": 2.0,
            "response_text": "",
            "passed": False,
        }
    )
    assert trace_no_routing.routing is None

    with pytest.raises(SchemaValidationError):
        RunTrace.from_dict(
            {
                "run_id": "r1",
                "arm": "full-prompt",
                "seed": 11,
                "case_id": "c1",
                "model_id": "m",
                "revision": PINNED_SHA,
                "input_tokens": 10,
                "output_tokens": 5,
                "ttft_ms": 1.0,
                "total_latency_ms": 2.0,
                "response_text": "ok",
                "passed": "true",
            }
        )
