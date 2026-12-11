# Skill LoRA Bench runbook

| | |
|---|---|
| Service owner | Repository maintainer (`mujakayadan`) |
| On-call rotation | Maintainer triage via GitHub Issues (`mujakayadan/skill-lora-bench`) |
| Escalation | Open a GitHub issue or revert offending PR on `dev` |
| Dashboards | GitHub Actions (`ci.yml`), `results/<run-id>/report.md`, `litemcp serve /health` |

## Deploy

Changes follow GitOps (`mujakayadan/<type>/<name>` → `dev` via squash-merge, then `dev` → `main` merge commit).

CPU verification and benchmark setup:

```sh
uv sync --locked
uv run ruff format --check . && uv run ruff check . && uv run ty check && uv run pytest && uv lock --check
```

GPU workstation setup (for Arm 3 distillation and `vLLM` runs):

```sh
uv sync --extra gpu
```

## Rollback

- **Code regression in `dev`:** Open a revert PR targeting `dev` and merge once `verify` passes.
- **Faulty LoRA adapter revision:** Pin `adapter_sha` in the run config back to the prior verified checkpoint under `adapters/` and re-run `skill-lora-bench run`.

## Configuration and secrets

- `HF_TOKEN`: Hugging Face read token for gated open-weight models, exported in shell environment (never committed).
- `OPS_MCP_TOKEN` / `~/.ops/serve.token`: Bearer token for loopback `litemcp serve` (`127.0.0.1:47821`).
- `LITEMCP_ROUTER_API_KEY`: Optional remote Decision-Model (`Clef`/`Jev`/`Gemini Decision 1`) API key read from environment.

## Monitoring and alerts

| Alert | Severity | Meaning | First response |
|---|---|---|---|
| `CiCheckFailed` | High | `ruff`, `ty`, `pytest`, or `uv lock --check` failed in CI | Reproduce locally with `uv sync --locked && uv run pytest` |
| `RouterErrorSpike` | Medium | `POST /route` returned non-200 or timed out (>250 ms) | Probe `http://127.0.0.1:47821/health` and inspect `litemcp serve` logs |
| `InferenceServerDown` | Medium | Local `vLLM` `/health` check failed before run | Verify `vLLM` process, GPU memory (`nvidia-smi`), and `--enable-lora` flags |

## Incident response

1. **Triage:** Check `results/<run-id>/errors.jsonl` and `litemcp serve` stderr logs (no credentials logged).
2. **Containment:** Abort inflight benchmark run; run `skill-lora-bench run --mock-router` if isolating inference vs. router failures.
3. **Recovery:** Restart `litemcp serve` or `vLLM` with pinned model SHA, then re-run failed seed.
4. **Follow-up:** Add a regression unit test under `tests/` before closing the issue.

## Backup and restore

All source code, eval fixtures, and architecture docs reside in Git (`mujakayadan/skill-lora-bench`). Derived datasets, LoRA checkpoints, and run scorecards are reproducible from pinned Hugging Face base model SHAs and `tickit` corpus tags.

## Disaster recovery

On clean workstation setup:

1. Install `uv` and Python 3.13.
2. Clone `mujakayadan/skill-lora-bench` and run `uv sync --locked` (plus `uv sync --extra gpu` on GPU hosts).
3. Re-generate LoRA checkpoints with `skill-lora-bench distill` (`RPO = 0` for committed configs/scripts; `RTO <= 30 min` including model pull).

## Routine operations

- **Dependency hygiene:** Review `uv.lock` and pinned CUDA/vLLM versions monthly via reviewed PRs.
- **Benchmark calibration:** Re-run the 3-arm suite whenever `tickit` `SKILL.md` corpus or `litemcp` router scoring changes.
