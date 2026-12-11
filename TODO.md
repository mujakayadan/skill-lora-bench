# Skill LoRA Bench delivery plan

## Milestones

| ID | Milestone | Exit criteria | Target date (YYYY-MM-DD) |
|---|---|---|---|
| M1 | Corpus loader and Arm 1 baseline | `EvalCase` loader, `full-prompt` runner, and CPU unit tests pass CI | 2026-12-18 |
| M2 | MoE Decision Router integration (Arm 2) | `litemcp /route` client, Tier-1/Tier-2 routing metrics, and mock + live tests pass | 2026-12-24 |
| M3 | Context distillation pipeline (Arm 3) | Teacher trajectory generator, `peft` LoRA distiller, and `vLLM` multi-LoRA runner verified | 2027-01-04 |
| M4 | Multi-seed benchmark & hardening | 3-seed paired evaluation report published, security/perf checks green, runbook rehearsed | 2027-01-10 |
| M5 | RL Orchestration & Exploration Bonus (Arm 4) | LOrE-style multi-turn RL rollout env, `TRL` `MT-GRPO` trainer, and 4-arm scorecard verified | 2027-01-20 |

```mermaid
gantt
  title Skill LoRA Bench Delivery Plan
  dateFormat YYYY-MM-DD
  section M1 Foundation
  E-01 Corpus and Arm 1 baseline :e01, 2026-12-11, 7d
  section M2 MoE Routing
  E-02 Decision-Model MoE client (Arm 2) :e02, after e01, 6d
  section M3 Skill Distillation
  E-03 Context-distilled LoRA pipeline (Arm 3) :e03, after e02, 11d
  section M4 Evaluation & Hardening
  E-04 Multi-seed benchmark and hardening :e04, after e03, 6d
  section M5 RL Orchestration
  E-05 Two-stage multi-turn RL orchestration (Arm 4) :e05, after e04, 10d
```

## Definition of done

Every task is done when all of these hold, in addition to its own acceptance criteria:

- [ ] Code, tests, and documentation changes are merged into `dev` through a reviewed pull request with green CI.
- [ ] Unit tests cover new behavior with `>= 85%` branch coverage on CPU-testable modules.
- [ ] `uv run ruff format --check . && uv run ruff check . && uv run ty check && uv run pytest && uv lock --check` passes cleanly.
- [ ] Security checks pass (no unpinned remote model refs, no secret logging).
- [ ] `ARCHITECTURE.md`, `docs/runbook.md`, and affected ADRs match the current code.

## E-01 Corpus loader and Arm 1 baseline

Establish typed benchmark schemas, `SKILL.md` / `tickit` eval ingestion, SHA-pinned model config validation, and the Arm 1 full-prompt runner.

### T-001 Implement corpus and eval fixture loader

- **Issue:** #4
- **Milestone:** M1
- **Depends on:** none
- **Traces:** FR-01, NFR-01, NFR-05, ARCHITECTURE.md §5 Containers
- **Estimate:** 2d

Create `src/skill_lora_bench/corpus.py` and `src/skill_lora_bench/models.py` defining `EvalCase`, `SkillDoc`, and `BenchmarkManifest`, parsing `SKILL.md` frontmatter and `tickit` eval JSON fixtures deterministically.

**Acceptance criteria**

- [x] `load_skill_corpus` and `load_eval_suite` load valid fixtures and raise structured errors on invalid schemas.
- [x] Unit tests in `tests/test_corpus.py` verify deterministic ordering and schema validation.

### T-002 Implement run manifest and OpenAI-compatible inference client

- **Issue:** #5
- **Milestone:** M1
- **Depends on:** T-001
- **Traces:** FR-02, FR-05, NFR-01, ARCHITECTURE.md §9 Interfaces
- **Estimate:** 2d

Create `src/skill_lora_bench/inference.py` and `src/skill_lora_bench/arm1.py` executing Arm 1 (`full-prompt`) against any OpenAI-compatible `vLLM` endpoint (with an in-memory mock transport for CPU CI) and recording `input_tokens`, `output_tokens`, `ttft_ms`, and `seed`.

**Acceptance criteria**

- [x] Arm 1 executes deterministically against a mock OpenAI server in `tests/test_arm1.py` and writes reproducible `RunTrace` JSON.

### T-003 Enforce pinned model revisions and GPU optional extra

- **Issue:** #6
- **Milestone:** M1
- **Depends on:** none
- **Traces:** NFR-02, NFR-04, ARCHITECTURE.md §10 Security
- **Estimate:** 1d

Configure `[project.optional-dependencies] gpu` (`torch`, `transformers`, `peft`, `vllm`) in `pyproject.toml` with portable `uv.lock` markers and add `assert_pinned_revision` validation refusing floating branches/tags on Hugging Face model configs.

**Acceptance criteria**

- [x] `uv sync --locked` passes on CPU CI without downloading CUDA wheels.
- [x] `tests/test_security.py` verifies unpinned model refs (`main`, `latest`) are rejected.

## E-02 Decision-Model MoE router integration (Arm 2)

Wire `litemcp serve` (`POST /route`) into Arm 2 so only activated skills and top-$k$ schemas enter the prompt.

### T-004 Implement `litemcp` `/route` HTTP client with secret redaction

- **Issue:** #7
- **Milestone:** M2
- **Depends on:** T-002
- **Traces:** FR-03, NFR-03, NFR-04, ARCHITECTURE.md §5 Containers
- **Estimate:** 2d

Create `src/skill_lora_bench/router_client.py` posting `RouteRequest` payloads to `http://127.0.0.1:47821/route` with Bearer token auth from env/token file, strict timeout enforcement, and header redaction in all error paths.

**Acceptance criteria**

- [x] `RouterClient` handles `200`, `401`, and timeout failures cleanly without exposing tokens in logs or exceptions.
- [x] Unit tests in `tests/test_router_client.py` verify routing payload/response parsing and redaction.

### T-005 Implement Arm 2 (`moe-prompt`) runner and routing metrics

- **Issue:** #8
- **Milestone:** M2
- **Depends on:** T-004
- **Traces:** FR-02, FR-03, FR-06, ARCHITECTURE.md §7 Runtime flows
- **Estimate:** 2d

Create `src/skill_lora_bench/arm2.py` combining `RouterClient` gating with selective `SKILL.md` / tool-schema injection, recording `routing_recall`, `routing_precision`, `routing_f1`, and `router_latency_ms` while preserving `litemcp hooks` outside model context.

**Acceptance criteria**

- [x] Arm 2 reduces prompt tokens vs. Arm 1 on multi-plugin fixtures and reports exact routing F1/recall metrics in `tests/test_arm2.py`.

## E-03 Context-distilled Skill-to-LoRA pipeline (Arm 3)

Distill stable core skills into rank-$r$ LoRA adapters and evaluate them via `vLLM` multi-LoRA serving.

### T-006 Build teacher trajectory generator for context distillation

- **Issue:** #9
- **Milestone:** M3
- **Depends on:** T-001, T-002
- **Traces:** FR-04, NFR-01, ARCHITECTURE.md §5 Containers
- **Estimate:** 2d

Create `src/skill_lora_bench/trajectories.py` generating prompt-stripped training pairs `(minimal_prompt, teacher_completion)` from full-skill teacher rollouts filtered by deterministic eval pass checks.

**Acceptance criteria**

- [x] Generates deterministic JSONL datasets keyed by corpus hash and verifies zero leaked secrets in `tests/test_trajectories.py`.

### T-007 Implement `peft` LoRA distiller and SHA-addressed adapter store

- **Issue:** #10
- **Milestone:** M3
- **Depends on:** T-003, T-006
- **Traces:** FR-04, NFR-01, ARCHITECTURE.md §8 Data
- **Estimate:** 3d

Create `src/skill_lora_bench/distill.py` running `peft` LoRA SFT over teacher trajectories, saving adapters with `adapter_meta.json` (base model SHA, seed, hyperparameters, SHA-256 digest), and supporting `--dry-run` config validation in CPU CI.

**Acceptance criteria**

- [x] `--dry-run` validates distillation configs and writes metadata schemas in `tests/test_distill.py`.

### T-008 Implement Arm 3 (`moe-lora`) runner with `vLLM` LoRA selection

- **Issue:** #11
- **Milestone:** M3
- **Depends on:** T-005, T-007
- **Traces:** FR-02, FR-05, ARCHITECTURE.md §7 Runtime flows
- **Estimate:** 2d

Create `src/skill_lora_bench/arm3.py` routing each turn via `RouterClient` while targeting the distilled LoRA adapter model identifier on `vLLM`, omitting baked skill text from the system prompt.

**Acceptance criteria**

- [x] Arm 3 exercises `RouterClient` + `vLLM` adapter selection in `tests/test_arm3.py` and logs token delta vs. Arms 1 and 2.

## E-04 Multi-seed evaluation, CLI, and hardening

Aggregate multi-seed scorecards, wire the user-facing CLI, and verify NFR latency/security gates.

### T-009 Implement multi-seed aggregator, CLI, and scorecard reporter

- **Issue:** #12
- **Milestone:** M4
- **Depends on:** T-005, T-008
- **Traces:** FR-06, FR-07, NFR-02, ARCHITECTURE.md §9 Interfaces
- **Estimate:** 2d

Create `src/skill_lora_bench/metrics.py`, `src/skill_lora_bench/report.py`, and `src/skill_lora_bench/cli.py` (`prepare`, `distill`, `run`, `report`) computing per-arm mean/std over seeds `[11, 29, 47]`, paired deltas vs. Arm 1, and regression exit codes.

**Acceptance criteria**

- [x] End-to-end mock 3-arm multi-seed run passes in `tests/test_cli.py` and emits `summary.json` + `report.md`.

### T-010 Run observability, security, and runbook verification

- **Issue:** #13
- **Milestone:** M4
- **Depends on:** T-009
- **Traces:** NFR-03, NFR-04, NFR-05, ARCHITECTURE.md §11 Observability
- **Estimate:** 1d

Verify structured stderr logging, secret redaction, `architecture_check`, and full CI verification (`ruff`, `ty`, `pytest`, `uv lock --check`) plus runbook rehearsal.

**Acceptance criteria**

- [x] `architecture_check` reports 0 errors and all CI checks pass cleanly.

## E-05 Two-stage multi-turn RL orchestration (Arm 4)

Implement LOrE-style Stage-2 multi-turn RL (`MT-GRPO` + exploration bonus + compact worker summaries + `SEAL` verifier-grounded failure replay) on top of Arm 3's SFT LoRA.

### T-011 Implement multi-turn rollout env with compact worker summaries and exploration metrics

- **Issue:** #20
- **Milestone:** M5
- **Depends on:** T-005, T-007
- **Traces:** FR-08, NFR-06, ARCHITECTURE.md §5 Containers, ADR-0004
- **Estimate:** 2d

Create `src/skill_lora_bench/rollout.py` executing multi-turn parallel tool/worker rollouts against `litemcp` (`POST /route` / `/mcp/_router` or mock environments), enforcing compact worker summary budgets and computing per-trajectory `exploration_diversity` (unique valid branches explored vs. redundant retries).

**Acceptance criteria**

- [x] Rollout env bounds worker summary length and records turn-level rewards plus `exploration_diversity` in `tests/test_rollout.py`.

### T-012 Implement Stage-2 `TRL` `MT-GRPO` LoRA trainer with exploration bonus and `SEAL` replay

- **Issue:** #21
- **Milestone:** M5
- **Depends on:** T-011
- **Traces:** FR-08, NFR-01, NFR-04, ARCHITECTURE.md §16 Open source and dependencies, ADR-0004
- **Estimate:** 3d

Create `src/skill_lora_bench/rl_train.py` running Stage-2 `TRL` `MT-GRPO` LoRA post-training initialized from Arm 3's SFT LoRA, combining downstream verifier rewards, an explicit exploration bonus, and `SEAL`-style verifier-grounded failure replay batches (with `--dry-run` validation in CPU CI).

**Acceptance criteria**

- [x] `--dry-run` validates `MT-GRPO` + exploration bonus + `SEAL` replay configs in `tests/test_rl_train.py` without GPU hardware.

### T-013 Implement Arm 4 (`moe-lora-rl`) runner and 4-arm comparative scorecard

- **Issue:** #22
- **Milestone:** M5
- **Depends on:** T-008, T-009, T-012
- **Traces:** FR-02, FR-06, FR-08, NFR-06, ARCHITECTURE.md §7 Runtime flows, ADR-0002, ADR-0004
- **Estimate:** 2d

Create `src/skill_lora_bench/arm4.py` and extend `cli.py` / `report.py` so Arm 4 (`moe-lora-rl`) runs side-by-side across seeds `[11, 29, 47]` and compares `exploration_diversity`, TTFT, token footprint, and pass rate against Arms 1, 2, and 3.

**Acceptance criteria**

- [x] Mock 4-arm multi-seed benchmark runs end-to-end in `tests/test_arm4.py` and emits paired Arm 4 vs. Arm 3 deltas in `summary.json` / `report.md`.
