<h1 align="center">skill-lora-bench</h1>

<p align="center">
  <em>4-arm empirical benchmark · Decision-Model MoE routing · Skill-to-LoRA distillation &amp; LOrE orchestration RL</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-%3E%3D3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python >= 3.13" />
  <img src="https://img.shields.io/badge/uv-managed-1A1B27?style=for-the-badge" alt="Managed with uv" />
  <img src="https://img.shields.io/badge/Experiment-4--Arm_Protocol-30A2FF?style=for-the-badge" alt="4-Arm Protocol" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-FE428E?style=for-the-badge" alt="MIT License" />
  </a>
</p>

---

Stuffing every `SKILL.md` guide and MCP tool schema into every turn burns input tokens, slows down time-to-first-token (TTFT), and degrades tool selection. Even worse, long chains of thought suffer from **exploration contraction**: models spend extra compute refining paths they already tried instead of delegating distinct directions.

`skill-lora-bench` isolates four mechanisms across a controlled multi-seed (`[11, 29, 47]`) evaluation suite on open-weight models (`vLLM`) routed through [litemcp](https://github.com/mujakayadan/litemcp), combining **Decision-Model MoE routing** (`Clef`, `Jev`, `Gemini Decision 1`), **context-distilled SFT LoRA** (`peft`), and **LOrE-style Stage-2 multi-turn RL** (`TRL` `MT-GRPO` with an exploration bonus, compact worker summaries, and `SEAL` failure replay).

## Why four arms?

| Arm | Skills &amp; policy delivery | MCP tool schemas | What it isolates |
| --- | --- | --- | --- |
| **Arm 1 (`full-prompt`)** | Full `SKILL.md` corpus in prompt | All server schemas in context | Baseline token cost, TTFT, and pass rate |
| **Arm 2 (`moe-prompt`)** | Activated skills only | Top-k schemas via `litemcp /route` | Gains from 2-tier Decision-Model MoE gating |
| **Arm 3 (`moe-lora-sft`)** | Core habits distilled into SFT LoRA | Dynamic/volatile schemas via `/route` | Gains from moving static skills into weights |
| **Arm 4 (`moe-lora-rl`)** | Stage-2 `MT-GRPO` LoRA + exploration bonus | Top-k schemas + compact worker summaries | Gains from curing exploration contraction (`LOrE`) |

## How it works

```mermaid
flowchart LR
  C["SKILL.md & Eval Suite"] --> R["Multi-Seed Runner (seeds 11, 29, 47)"]
  R -->|"Arm 1: full context"| V["vLLM Server"]
  R -->|"Arm 2-4: POST /route"| L["litemcp serve (Clef / Decision Gate)"]
  L -->|"Top-k experts & schemas"| R
  D["Teacher Trajectories + PEFT (Arm 3 SFT)"] -->|"Base LoRA"| RL["TRL MT-GRPO + Exploration Bonus (Arm 4 RL)"]
  RL -->|"SHA-pinned LoRA"| V
  V --> M["Metrics & Scorecard (TTFT · Tokens · F1 · Diversity · Pass Rate)"]
```

## Architecture & planned modules

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>Decision-Model MoE client</h3>
      <p>Calls <code>litemcp serve</code> (<code>POST /route</code>) with Bearer auth and strict timeouts to score Tier-1 MCP experts and Tier-2 tools without leaking credentials.</p>
      <p><code>src/skill_lora_bench/router_client.py</code> · <a href="TODO.md#t-004-implement-litemcp-route-http-client-with-secret-redaction">T-004</a></p>
    </td>
    <td width="50%" valign="top">
      <h3>Offline Skill-to-LoRA distiller</h3>
      <p>Distills teacher trajectories into SHA-addressed <code>peft</code> LoRA adapters while keeping fast-changing CLI flags and safety rules in gated context and deterministic <code>litemcp hooks</code>.</p>
      <p><code>src/skill_lora_bench/distill.py</code> · <a href="TODO.md#t-007-implement-peft-lora-distiller-and-sha-addressed-adapter-store">T-007</a></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>Two-stage LOrE RL &amp; rollout env</h3>
      <p>Runs Stage-2 <code>TRL</code> <code>MT-GRPO</code> over multi-turn tool/worker rollouts with an exploration diversity bonus, compact worker summaries, and <code>SEAL</code> failure replay.</p>
      <p><code>src/skill_lora_bench/rl_train.py</code> · <a href="TODO.md#t-011-implement-multi-turn-rollout-env-with-compact-worker-summaries-and-exploration-metrics">T-011..T-013</a></p>
    </td>
    <td width="50%" valign="top">
      <h3>Paired scorecard reporter</h3>
      <p>Aggregates prompt tokens, TTFT, routing precision/recall/F1, exploration diversity, and pass-rate deltas across seeds into reproducible JSON and Markdown reports.</p>
      <p><code>src/skill_lora_bench/report.py</code> · <a href="TODO.md#t-009-implement-multi-seed-aggregator-cli-and-scorecard-reporter">T-009</a></p>
    </td>
  </tr>
</table>

See [ARCHITECTURE.md](ARCHITECTURE.md), [TODO.md](TODO.md), [docs/runbook.md](docs/runbook.md), and the [ADRs](docs/adr/0001-record-architecture-decisions.md) for the full system design, SOTA exemplars (`LOrE`, `MT-GRPO`, `M-GRPO`, `SEAL`, `Doc-to-LoRA`, `Clef`), and delivery plan.

## Development

Requires **Python >= 3.13** and [uv](https://docs.astral.sh/uv/).

```shell
uv sync --locked                 # install pinned CPU dependencies
uv run prek install              # install Git pre-commit and pre-push hooks
uv run ruff format --check .     # verify formatting
uv run ruff check .              # lint with Ruff
uv run ty check                  # static type check
uv run pytest                    # run test suite with branch coverage
uv lock --check                  # verify uv.lock matches pyproject.toml
uv build                         # build wheel and sdist
```

Repo-level agent lifecycle hooks are declared in [litemcp.hooks.json](litemcp.hooks.json), and project conventions live in [AGENTS.md](AGENTS.md).

## License

[MIT](LICENSE)
