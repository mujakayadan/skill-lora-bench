# Skill LoRA Bench architecture

`skill-lora-bench` is a reproducible 6-arm empirical evaluation harness measuring token footprint, streaming first-token TTFT, routing F1/recall, read/write policy violation rate, exploration diversity, and task pass rate across **full-prompt baseline (`full-prompt`)**, **unstructured Okapi BM25 retrieval (`rag-bm25`)**, **Decision-Model (`Clef` / `Jev` / `Gemini Decision 1`) MoE routing (`moe-prompt`)**, **promptless SFT LoRA (`moe-lora-sft`)**, **hybrid SFT LoRA + routed schemas (`moe-lora-hybrid`)**, and **LOrE-style Stage-2 multi-turn RL (`moe-lora-rl`)** across `train`, held-out `test_id`, and OOD `test_churn` splits on local open-weight language models.

| | |
|---|---|
| Owner | Repository maintainer (`mujakayadan`) |
| Repository | `mujakayadan/skill-lora-bench` |
| Platform | Local GPU workstation (Linux / Windows NVIDIA CUDA) + Python 3.13 / `vLLM` / `litemcp` |
| Status | Accepted |

## 1. Context and scope

### In scope

- Controlled 6-arm multi-seed evaluation runner executing 3-slice suites (`data/evals/tickit_train.json`, held-out `tickit_test_id.json`, OOD skill-churn `tickit_test_churn.json`) with true SSE first-token TTFT telemetry (`--stream-ttft`):
  - **Arm 1 (`full-prompt`)**: injects full `SKILL.md` rules and MCP schemas directly into the system prompt.
  - **Arm 1b (`rag-bm25`)**: retrieves top-$k$ `SKILL.md` docs and tool schemas with Okapi BM25 without tier gating or KV-cache prefix ordering.
  - **Arm 2 (`moe-prompt`)**: invokes `litemcp serve` (`POST /route` / `/mcp/_router`) with `Clef` or lexical Decision-Model gating to inject only top-$k$ activated skills and policy-gated tool schemas.
  - **Arm 3a (`moe-lora-sft`)**: promptless SFT LoRA ablation omitting both `SKILL.md` text and tool schemas to isolate raw parametric recall.
  - **Arm 3b (`moe-lora-hybrid`)**: pairs distilled SFT LoRA weights (behavioral habits) with `litemcp`-routed read/write policy-gated tool schemas in context.
  - **Arm 4 (`moe-lora-rl`)**: applies LOrE-style Stage-2 multi-turn RL (`MT-GRPO` turn-level credit assignment + explicit exploration bonus + SEAL failure replay) on top of Arm 3's SFT LoRA alongside routed tool schemas.
- Multi-seed experiment orchestration (`seeds = [11, 29, 47]`), statistical aggregation (mean, standard deviation, paired delta vs. Arm 1), and JSON/Markdown scorecard emission.
- Offline LoRA training pipeline (`distill`) converting curated `(prompt, skill_trace, target_behavior)` datasets into rank-$r$ LoRA adapters without catastrophic forgetting on general coding benchmarks.

### Out of scope

- Hosting a public multi-tenant inference API or serving closed proprietary models (frontier models cannot load custom LoRA weights).
- Replacing deterministic OS-process safety hooks (`litemcp hooks` / `ops-core`) with learned weights.
- Dynamic per-turn runtime hypernetwork weight synthesis inside coding IDE harnesses (handled offline via adapter distillation in M3/M4).

### Constraints

- Python `>= 3.13` managed via `uv` with `uv.lock` committed and `uv sync --locked` in CI; CUDA/PyTorch dependencies isolated in the `gpu` optional dependency group so CPU CI runs fast without multi-GB wheel downloads.
- Zero secrets, tokens, or personal/machine-specific paths in repository configs, fixtures, or benchmark artifacts.
- Reproducible seeds and immutable model/adapter revisions (pinned Hugging Face commit SHAs or exact local manifest digests).

### Success metrics

| Metric | Target | Measured by |
|---|---|---|
| Prompt token reduction (Arm 2 & 3 vs. Arm 1) | >= 60% reduction in baseline input tokens per turn | Token counter in `runner.metrics` |
| Routing recall@k (Arm 2) | >= 0.95 recall on ground-truth skill/tool selection evals | `metrics.routing_f1` over labeled eval fixtures |
| Task pass rate parity (Arm 3 vs. Arm 1) | >= 0.00 delta (non-inferior) on `evals/` with >= 30% lower TTFT | Multi-seed paired runner report (`results/summary.json`) |
| CI verification speed | <= 60 s CPU test/lint/typecheck pass on GitHub Actions | `.github/workflows/ci.yml` (`ruff`, `ty`, `pytest`) |

## 2. Requirements

### Functional

| ID | Requirement | Actor | Priority |
|---|---|---|---|
| FR-01 | Load `SKILL.md` corpora and `tickit` policy/contract eval fixtures into typed benchmark cases | Researcher | Must |
| FR-02 | Execute Arm 1 (`full-prompt`), Arm 2 (`moe-prompt`), Arm 3 (`moe-lora-sft`), and Arm 4 (`moe-lora-rl`) under identical seed and temperature settings | Researcher | Must |
| FR-03 | Query `litemcp serve` (`POST /route`) or an in-process `Clef`/`Decision` adapter to record Tier-1/Tier-2 expert gating scores | Runner | Must |
| FR-04 | Distill stable core skills into rank-$r$ LoRA adapters via `peft` + `transformers` using synthetic + real teacher trajectories | Trainer | Must |
| FR-05 | Serve base open-weight models and dynamically hot-swapped LoRA adapters via `vLLM` OpenAI-compatible API | Serving Engine | Must |
| FR-06 | Compute per-arm token footprint, TTFT, total latency, routing precision/recall/F1, and pass rate across >= 3 seeds | Evaluator | Must |
| FR-07 | Emit reproducible JSON + Markdown comparison reports and flag failing/regressing arms deterministically | Evaluator | Must |
| FR-08 | Train Stage-2 multi-turn RL orchestration LoRAs via `TRL` (`MT-GRPO` + exploration bonus + SEAL verifier-grounded failure replay) over `litemcp` tool/worker rollouts | Trainer | Should |

### Non-functional

| ID | Quality | Requirement | Target | Measured by |
|---|---|---|---|---|
| NFR-01 | Reproducibility | Pin all dataset splits, base model revisions, seeds, and LoRA configs in run manifests | 100% deterministic seed replay on same hardware | `tests/test_manifest.py` |
| NFR-02 | Portability | CPU-only unit tests and linters run cleanly on GitHub Actions without GPU/CUDA | 100% CI pass rate via `uv sync --locked` | `.github/workflows/ci.yml` |
| NFR-03 | Latency | Router + adapter selection overhead per turn stays below threshold | <= 250 ms p95 routing + adapter selection overhead | `metrics.router_latency_ms` |
| NFR-04 | Security | Reject unpinned remote Hugging Face model refs without revision SHA; never log API keys or tokens | 0 unpinned remote model refs or secret leaks in logs | `ruff` (`S` rules) + `tests/test_security.py` |
| NFR-05 | Maintainability | Strict Ruff lint/format, `ty` static types, and >= 85% branch coverage on core non-GPU modules | 0 lint/type errors and passing coverage threshold | `uv run pytest` |
| NFR-06 | Exploration | Sustain non-redundant multi-turn exploration (unique valid tool/strategy branches per task) in Arm 4 vs. Arm 3 | >= 1.5x unique valid branches explored on multi-step evals | `metrics.exploration_diversity` |

## 3. Use cases

```mermaid
flowchart LR
  researcher["Researcher"]
  ci["GitHub Actions CI"]
  subgraph system["Skill LoRA Bench"]
    uc1(["UC-01 Load corpus and eval cases"])
    uc2(["UC-02 Distill skill LoRA adapter"])
    uc3(["UC-03 Run 3-arm multi-seed benchmark"])
    uc4(["UC-04 Compare and export scorecards"])
  end
  researcher --- uc1
  researcher --- uc2
  researcher --- uc3
  researcher --- uc4
  ci --- uc1
  uc3 -. includes .-> uc1
  uc4 -. extends .-> uc3
```

| ID | Use case | Actor | Trigger | Main flow | Alternate flows | Realizes |
|---|---|---|---|---|---|---|
| UC-01 | Load corpus and eval cases | Researcher / CI | Runs `skill-lora-bench prepare` | Parses `SKILL.md` frontmatter and eval fixtures, validates schemas, writes split manifest | Fails fast on malformed fixture schema | FR-01, NFR-01 |
| UC-02 | Distill skill LoRA adapter | Researcher | Runs `skill-lora-bench distill` | Generates context-distillation pairs from teacher traces, trains `peft` LoRA adapter, saves pinned adapter manifest | Dry-run mode validates config without GPU | FR-04, NFR-01, NFR-04 |
| UC-03 | Run 4-arm multi-seed benchmark | Researcher | Runs `skill-lora-bench run` | Loops over seeds `[11, 29, 47]` across Arms 1–4, queries `litemcp` router and `vLLM`, records metrics | Runs mock provider in CPU CI | FR-02, FR-03, FR-05, FR-08, NFR-03, NFR-06 |
| UC-04 | Compare and export scorecards | Researcher | Runs `skill-lora-bench report` | Aggregates multi-seed metrics, computes paired deltas vs. Arm 1, emits JSON + Markdown summary | Exits non-zero when `--fail-on-regression` triggers | FR-06, FR-07, NFR-02 |

## 4. System context

```mermaid
flowchart LR
  researcher["Researcher<br/>[Person]"]
  bench["Skill LoRA Bench<br/>[Python 3.13 CLI & Harness]"]
  litemcp["litemcp serve<br/>[Local MoE Decision Router]"]
  vllm["vLLM Inference Server<br/>[Open-Weight + LoRA Runtime]"]
  hf["Hugging Face Hub<br/>[Pinned Model & Dataset Store]"]
  tickit["tickit Corpus & Evals<br/>[Local Benchmark Inputs]"]

  researcher -->|"Runs distill, bench, and report (CLI)"| bench
  bench -->|"Routes experts and tools (HTTP POST /route)"| litemcp
  bench -->|"Sends completions with LoRA selection (OpenAI HTTP)"| vllm
  bench -->|"Pulls SHA-pinned base weights (HTTPS)"| hf
  bench -->|"Reads SKILL.md and eval cases (Filesystem)"| tickit
```

## 5. Containers

```mermaid
flowchart TB
  subgraph boundary["Skill LoRA Bench"]
    cli["CLI & Experiment Orchestrator<br/>[Python 3.13 / uv]"]
    corpus["Corpus & Eval Loader<br/>[Python / pathlib]"]
    router_client["MoE Decision Router Client<br/>[HTTP client -> litemcp /route]"]
    distiller["Skill Context Distiller<br/>[PyTorch / transformers / PEFT]"]
    evaluator["Multi-Seed Metrics & Reporter<br/>[Python / JSON + Markdown]"]
    artifacts[("Run Artifacts & Adapters<br/>[Local Disk / safetensors + JSON]")]
  end

  cli -->|"Loads benchmark cases"| corpus
  cli -->|"Queries Tier-1/Tier-2 gating"| router_client
  cli -->|"Launches Arm 3 training"| distiller
  cli -->|"Records arm trajectories"| evaluator
  distiller -->|"Writes LoRA weights & SHA"| artifacts
  evaluator -->|"Writes scorecards & traces"| artifacts
```

### CLI & Experiment Orchestrator

- **Responsibility:** Parse CLI commands (`prepare`, `distill`, `run`, `report`), enforce pinned revisions and multi-seed matrices, and coordinate Arms 1–3 cleanly.
- **Technology:** Python 3.13 (`src/skill_lora_bench/cli.py`, `runner.py`).
- **Interfaces:** CLI entry points and Python runner API.
- **Data owned:** Run configuration manifests (`runs/<run-id>/config.json`).
- **Scaling unit:** Single orchestrator process driving sequential or bounded-concurrency inference requests.

### Corpus & Eval Loader

- **Responsibility:** Parse `SKILL.md` documents, `registry/index.json` expert metadata, and labeled routing/task evaluation suites into immutable `EvalCase` records.
- **Technology:** Python 3.13 standard library (`src/skill_lora_bench/corpus.py`).
- **Interfaces:** `load_eval_suite`, `load_skill_corpus`.
- **Data owned:** Normalized dataset splits under `data/processed/`.
- **Scaling unit:** In-memory batch loader.

### MoE Decision Router Client

- **Responsibility:** Query `litemcp serve` (`POST /route`) or an in-process `Clef`/lexical mock scorer to obtain activated experts, top-$k$ tools, policy flags, and routing latency.
- **Technology:** Python `urllib` / `http.client` (`src/skill_lora_bench/router_client.py`).
- **Interfaces:** Consumes `litemcp` `POST /route` (`Authorization: Bearer <token>`).
- **Data owned:** Stateless per-turn routing telemetry.
- **Scaling unit:** Async/concurrent HTTP client bounded to max inflight requests.

### Skill Context Distiller

- **Responsibility:** Generate context-distillation training trajectories from teacher prompts with full `SKILL.md` context and train rank-$r$ LoRA adapters using `peft` so the student reproduces target tool/policy behavior with empty skill context.
- **Technology:** Python 3.13 + optional `gpu` extra (`torch`, `transformers`, `peft`) in `src/skill_lora_bench/distill.py`.
- **Interfaces:** `distill_skill_adapter(config)` CLI/library entry point.
- **Data owned:** LoRA checkpoints (`adapters/<skill-set>/<sha256>/`).
- **Scaling unit:** Single-GPU training job (LoRA on 7B–8B model).

### Multi-Seed Metrics & Reporter

- **Responsibility:** Compute token counts, TTFT, routing F1/recall, and task pass rates across seeds, calculate paired deltas against Arm 1, and write JSON/Markdown scorecards.
- **Technology:** Python 3.13 (`src/skill_lora_bench/metrics.py`, `report.py`).
- **Interfaces:** `aggregate_runs`, `render_markdown_report`.
- **Data owned:** `results/<run-id>/summary.json` and `results/<run-id>/report.md`.
- **Scaling unit:** Single post-run aggregation pass.

## 6. Deployment

![Local evaluation and distillation topology](docs/architecture/runtime.png)

Local workstation topology (no cloud deployment required):

| Component | Purpose | Configuration | Environments |
|---|---|---|---|
| `skill-lora-bench` CLI | Orchestrates corpus loading, distillation, 3-arm runs, and reporting | Python 3.13, `uv sync --locked` (CPU) or `uv sync --extra gpu` (CUDA) | Local workstation & GitHub Actions CPU CI |
| `litemcp serve` | Loopback MoE Decision Router (`POST /route`) and MCP hub | `127.0.0.1:47821`, Bearer token auth (`~/.ops/serve.token`) | Local workstation (mocked in CI) |
| `vLLM` server | Serves pinned open-weight base model + hot-swapped LoRA adapters | `--enable-lora`, OpenAI-compatible HTTP on `127.0.0.1:8000` | Local GPU workstation (mocked in CI) |

## 7. Runtime flows

### 3-arm multi-seed benchmark execution

```mermaid
sequenceDiagram
  autonumber
  actor R as Researcher
  participant B as skill-lora-bench
  participant L as litemcp /route
  participant V as vLLM Server

  R->>B: run --arms 1,2,3 --seeds 11,29,47
  loop For each seed and eval case
    Note over B,V: Arm 1 (full-prompt baseline)
    B->>V: POST /v1/chat/completions (all skills + all schemas)
    V-->>B: Completion + usage + TTFT
    Note over B,L: Arm 2 (Clef/Decision MoE + prompt skills)
    B->>L: POST /route (query + activeExperts)
    L-->>B: Activated experts + top-k schemas + latencyMs
    B->>V: POST /v1/chat/completions (gated skills + schemas)
    V-->>B: Completion + usage + TTFT
    Note over B,V: Arm 3 (MoE + distilled Skill LoRA)
    B->>V: POST /v1/chat/completions (model=base+skill-lora, minimal prompt)
    V-->>B: Completion + usage + TTFT
  end
  B-->>R: Paired summary.json + report.md
```

## 8. Data

```mermaid
erDiagram
  EVAL_CASE ||--o{ ARM_RUN : evaluated_in
  SKILL_CORPUS ||--o{ LORA_ADAPTER : distilled_into
  LORA_ADAPTER ||--o{ ARM_RUN : loaded_by
  ARM_RUN ||--|{ SEED_METRIC : produces
```

| Entity | Owner | Classification | Retention | Encryption | Key access patterns |
|---|---|---|---|---|---|
| `EVAL_CASE` | Corpus Loader | Public / Internal | Git-tracked fixtures | None (non-sensitive) | Sequential scan per run |
| `LORA_ADAPTER` | Skill Distiller | Internal | Local disk, SHA-indexed | Filesystem permissions | Loaded by `adapter_id` + `revision` |
| `ARM_RUN` / `SEED_METRIC` | Reporter | Internal | Local `results/` gitignored | None | Aggregated by `(arm, seed)` |

## 9. Interfaces

- **CLI:** `skill-lora-bench <prepare|distill|run|report> [options]` (`--json` outputs structured summary to stdout; diagnostics log to stderr).
- **Consumed HTTP API (`litemcp serve`):** `POST http://127.0.0.1:47821/route` with `Authorization: Bearer <token>`, payload `{ query, topKExperts, topKTools, threshold, includeWrite, includePrivileged, activeExperts }`.
- **Consumed HTTP API (`vLLM`):** `POST http://127.0.0.1:8000/v1/chat/completions` with pinned `model` / LoRA adapter identifier and `seed`.

## 10. Security

- Never embed API keys, Hugging Face tokens, or loopback Bearer tokens in configs or logs; read `HF_TOKEN`, `OPS_MCP_TOKEN`, and `LITEMCP_ROUTER_API_KEY` from environment or `0600` token files.
- Enforce immutable commit SHA / digest pinning on any remote Hugging Face model reference (`^[0-9a-f]{40}$` or pinned local path) before downloading weights.
- Bind local inference and router servers strictly to `127.0.0.1`.

### Threat model

| Boundary | Threat (STRIDE) | Scenario | Mitigation | Task |
|---|---|---|---|---|
| Remote model download | Tampering | Floating `main` branch on Hugging Face swaps weights silently | Require 40-char commit SHA revision in model config | T-003 |
| Router HTTP client | Information Disclosure | Bearer token printed in error logs on HTTP failure | Redact `Authorization` header and log status code only | T-004 |
| Distilled weights vs. guardrails | Elevation of Privilege | Distilled LoRA bypasses safety check if hooks are removed | Keep deterministic `litemcp hooks` outside model weights | T-005 |

## 11. Observability

| SLI | SLO | Window | Alert | Runbook |
|---|---|---|---|---|
| CI check pass rate | 100% on `dev` / `main` PRs | Per commit | `CiCheckFailed` | `docs/runbook.md#monitoring-and-alerts` |
| Router HTTP error rate | < 1% non-200 responses during benchmark | Per run | `RouterErrorSpike` | `docs/runbook.md#monitoring-and-alerts` |
| vLLM server availability | 100% `/health` readiness before Arm 1–3 execution | Per run | `InferenceServerDown` | `docs/runbook.md#monitoring-and-alerts` |

## 12. Scalability and performance

- CPU unit tests and structural validation run in under 5 seconds without GPU dependencies.
- Multi-seed runs (`3 seeds x 3 arms`) bound concurrent HTTP requests (`max_concurrency = 4`) to prevent KV-cache thrashing on single-GPU `vLLM` servers while measuring clean TTFT distributions.

## 13. Resilience and disaster recovery

| Failure | Impact | Detection | Handling | RTO |
|---|---|---|---|---|
| `litemcp serve` unreachable during Arm 2/3 | Benchmark run aborts before completing | Pre-flight `/health` probe fails | Start `litemcp serve` or re-run with `--mock-router` for offline dry runs | <= 2 min |
| `vLLM` OOM during multi-adapter Arm 3 | Inference returns HTTP 500 | Non-200 status + stderr log | Lower `--max-lora-rank` or `--max-model-len` and resume from last checkpointed seed | <= 5 min |
| Interrupted long GPU training run | Partial LoRA checkpoint lost | Missing `adapter_config.json` | Resume from periodic `save_steps` checkpoint | <= 5 min |

## 14. Environments and delivery

- **Branch model:** One-way GitOps (`mujakayadan/<type>/<name>` → `dev` via squash-merge, `dev` → `main` via merge commit).
- **CI (`.github/workflows/ci.yml`):** `uv sync --locked`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run ty check`, `uv run pytest`, `uv lock --check`.
- **GPU execution:** Local workstation with `uv sync --extra gpu` targeting pinned CUDA PyTorch wheels.

## 15. Cost

| Service | Environment | Assumption | Monthly estimate |
|---|---|---|---|
| Local GPU workstation | Dev / Experimentation | Existing local NVIDIA GPU hardware | \$0 |
| GitHub Actions CPU CI | CI/CD | Public repository within GitHub Free runner limits | \$0 |

## 16. Open source and dependencies

| Component | Purpose | Version | License | Scorecard | Verdict | Rationale |
|---|---|---|---|---|---|---|
| `transformers` (`huggingface/transformers`) | Model loading, tokenization, and distillation trainer | Pinned in `uv.lock` (`gpu` extra) | Apache-2.0 | 6.4 (2026-08) | Adopt | Standard open-weight transformer runtime and tokenizer |
| `peft` (`huggingface/peft`) | Parameter-efficient LoRA adapter training and checkpoint format | Pinned in `uv.lock` (`gpu` extra) | Apache-2.0 | N/A | Adopt | De facto LoRA standard compatible with `vLLM` multi-LoRA serving |
| `vllm` (`vllm-project/vllm`) | Open-weight inference with dynamic multi-LoRA adapter hot-swapping | Pinned in `uv.lock` (`gpu` extra) | Apache-2.0 | N/A | Adopt | High-throughput serving with native LoRA adapter switching and TTFT telemetry |
| `litemcp` (`mujakayadan/litemcp`) | 2-tier Decision-Model MoE MCP router (`POST /route`, `/mcp/_router`) | `>= 0.7.0` | MIT | N/A | Adopt | Zero-dep local MoE gateway over `Clef`/`Jev`/`Gemini Decision 1` |
| `trl` (`huggingface/trl`) | Single-GPU SFT, GRPO, and multi-turn RL post-training over LoRA | Pinned in `uv.lock` (`gpu` extra) | Apache-2.0 | N/A | Adopt | Clean HF-native LoRA RL loop for Stage-2 `MT-GRPO` orchestration training (`ADR-0004`) |
| `verl` (`volcengine/verl`) | Distributed HybridFlow multi-turn agent RL (`PPO`/`GRPO`) | N/A | Apache-2.0 | 6.1 (2026-01; Vulnerabilities 0/10) | Trial | Reserve for multi-GPU scaling after single-GPU `TRL` baseline passes; audit CVEs before adoption |
| `Doc-to-LoRA` / hypernetwork weights | Single-forward-pass hypernetwork LoRA generation | Research prototype | Various | N/A | Reject (for M1–M3) | High training complexity; offline context distillation establishes baseline first (`ADR-0003`) |

| Exemplar | What this design takes from it | License |
|---|---|---|
| CMU `LOrE` (`IanYHWu/LOrE`, `arXiv:2612.13552`) | Two-stage orchestration training (midtraining + multi-turn RL with exploration bonus) and compact worker summaries to prevent exploration contraction | Research |
| `MT-GRPO` & `M-GRPO` (2025–2026) | Turn-level credit assignment across multi-turn tool rollouts and hierarchical orchestrator-worker reward alignment | Research |
| MIT `SEAL` (Self-Adapting LLMs) | Verifier-grounded failure diagnostics converted into targeted synthetic SFT/LoRA self-edits | Research |
| Sakana AI *Text-to-LoRA / Doc-to-LoRA* | Context distillation objective (matching teacher prompt-conditioned distribution with empty skill context) | Research |
| Cloudflare `Clef` & `litemcp` MoE Router | Single-prefill calibrated decision scoring for sparse Tier-1/Tier-2 expert gating | MIT / Open Weights |

## 17. Decisions

| ADR | Decision | Status |
|---|---|---|
| [0001](docs/adr/0001-record-architecture-decisions.md) | Record architecture decisions under `docs/adr/` | Accepted |
| [0002](docs/adr/0002-three-arm-evaluation-protocol.md) | Standardize 4-arm multi-seed evaluation protocol (`full-prompt`, `moe-prompt`, `moe-lora-sft`, `moe-lora-rl`) | Accepted |
| [0003](docs/adr/0003-context-distillation-vs-hypernetwork-lora.md) | Start Arm 3 with offline context-distilled LoRAs before hypernetworks | Accepted |
| [0004](docs/adr/0004-two-stage-orchestration-rl-and-exploration-bonus.md) | Add Stage-2 multi-turn RL (`MT-GRPO` + exploration bonus + compact worker summaries) as Arm 4 | Accepted |

## 18. Risks

| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| Multi-LoRA interference degrades syntax accuracy when composing skills | Medium | High | Distill a single unified core-skill LoRA in Arm 3 first; keep exact CLI flags in gated context | Maintainer |
| Router false negatives drop required skills before inference | Medium | Medium | Measure `routing_recall@k` explicitly in Arm 2 and retain escape-hatch discovery | Maintainer |
| Local GPU VRAM limits restrict 8B model + LoRA batch sizes | Medium | Medium | Support 4-bit QLoRA (`bitsandbytes`) option and bounded context lengths | Maintainer |

## 19. Glossary

| Term | Meaning |
|---|---|
| Arm | An experimental configuration compared under identical inputs and seeds (`full-prompt`, `moe-prompt`, `moe-lora`) |
| Context distillation | Training a student model (or LoRA adapter) with empty context to match a teacher model conditioned on full skill instructions |
| Decision model | A single-prefill scoring model (`Clef`, `Jev`, `Gemini Decision 1`) emitting calibrated probabilities over typed questions without generating text tokens |
| TTFT | Time To First Token, measuring prompt prefill and routing latency before decoding begins |
