<h1 align="center">skill-lora-bench</h1>

<p align="center">
  <em>3-arm empirical benchmark · Decision-Model MoE routing · Context-distilled Skill-to-LoRA weights</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-%3E%3D3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python >= 3.13" />
  <img src="https://img.shields.io/badge/uv-managed-1A1B27?style=for-the-badge" alt="Managed with uv" />
  <img src="https://img.shields.io/badge/Experiment-3--Arm_Protocol-30A2FF?style=for-the-badge" alt="3-Arm Protocol" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-FE428E?style=for-the-badge" alt="MIT License" />
  </a>
</p>

---

Stuffing every `SKILL.md` guide and MCP tool schema into every agent turn burns input tokens, slows down time-to-first-token (TTFT), and degrades tool selection. Two complementary ideas fix different parts of that bottleneck: routing only the active MCP experts and tools per turn with a single-prefill Decision Model (`Clef`, `Jev`, or `Gemini Decision 1`), and distilling stable behavioral habits directly into LoRA adapter weights (`peft` + `transformers`).

`skill-lora-bench` isolates both effects cleanly across a controlled three-arm, multi-seed (`[11, 29, 47]`) evaluation suite built on open-weight models served via `vLLM` and routed through [litemcp](https://github.com/mujakayadan/litemcp).

## Why three arms?

| Arm | Skills delivery | MCP tool schemas | What it isolates |
| --- | --- | --- | --- |
| **Arm 1 (`full-prompt`)** | Full `SKILL.md` corpus in prompt | All server schemas in context | Baseline token cost, TTFT, and pass rate |
| **Arm 2 (`moe-prompt`)** | Activated skills only | Top-k schemas via `litemcp /route` | Gains from 2-tier Decision-Model MoE gating |
| **Arm 3 (`moe-lora`)** | Core habits distilled into LoRA | Dynamic/volatile schemas via `/route` | Gains from moving stable skills into weights |

## How it works

```mermaid
flowchart LR
  C["SKILL.md & Eval Suite"] --> R["Multi-Seed Runner (seeds 11, 29, 47)"]
  R -->|"Arm 1: full context"| V["vLLM Server"]
  R -->|"Arm 2 & 3: POST /route"| L["litemcp serve (Clef / Decision Gate)"]
  L -->|"Top-k experts & schemas"| R
  D["Teacher Trajectories + PEFT"] -->|"Arm 3: SHA-pinned LoRA"| V
  V --> M["Metrics & Scorecard (TTFT · Tokens · F1 · Pass Rate)"]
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
      <h3>Corpus &amp; multi-seed runner</h3>
      <p>Parses <code>SKILL.md</code> frontmatter and labeled eval fixtures into immutable cases, then runs Arms 1, 2, and 3 across fixed random seeds with mock CI transports.</p>
      <p><code>src/skill_lora_bench/corpus.py</code> · <a href="TODO.md#t-001-implement-corpus-and-eval-fixture-loader">T-001..T-008</a></p>
    </td>
    <td width="50%" valign="top">
      <h3>Paired scorecard reporter</h3>
      <p>Aggregates prompt tokens, TTFT, routing precision/recall/F1, and pass-rate deltas against Arm 1 into reproducible JSON and Markdown reports.</p>
      <p><code>src/skill_lora_bench/report.py</code> · <a href="TODO.md#t-009-implement-multi-seed-aggregator-cli-and-scorecard-reporter">T-009</a></p>
    </td>
  </tr>
</table>

See [ARCHITECTURE.md](ARCHITECTURE.md), [TODO.md](TODO.md), [docs/runbook.md](docs/runbook.md), and the [ADRs](docs/adr/0001-record-architecture-decisions.md) for the full system design and delivery plan.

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
