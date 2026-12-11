# 0004. Two-stage orchestration RL with exploration bonus and compact worker summaries

## Status

Accepted

## Context

CMU's *LOrE* (`arXiv:2612.13552`) shows that base models and SFT-only models suffer from **exploration contraction** as chain-of-thought or agent trajectories lengthen: they spend increasing compute refining already-tried paths, solve sub-tasks inline instead of delegating, propose redundant worker directions, and terminate early. Meanwhile, multi-turn RL methods (`MT-GRPO`, `M-GRPO`) and self-adaptation loops (`SEAL`) show that small language models (4B–27B) can outperform much larger un-trained orchestrators when trained with turn-level credit assignment, exploration diversity bonuses, and verifier-grounded failure replay.

## Decision

Adopt a two-stage post-training pipeline for Arm 4 (`moe-lora-rl`) on top of Arm 3's context-distilled SFT LoRA:

1. **Stage 1 (Midtraining / SFT, Arm 3):** Distill core skills and structured orchestration trajectories (delegation syntax, parallel tool/sub-agent fan-out, compact worker summary consumption) into the base SFT LoRA.
2. **Stage 2 (Multi-turn RL, Arm 4):** Optimize the SFT LoRA using `TRL` (`huggingface/trl`) with `MT-GRPO`-style turn-level credit assignment combining:
   - **Downstream task reward:** deterministic pass/fail from eval verifiers and `litemcp hooks` compliance.
   - **Exploration bonus:** positive reward for proposing distinct, non-redundant tool/worker branches (`exploration_diversity`) and penalizing duplicate failing calls.
   - **Compact worker summary protocol:** parallel worker/tool outputs return bounded summaries to the orchestrator so orchestrator context grows slowly across multi-turn rollouts.
   - **SEAL verifier-grounded replay:** failing rollouts emit structured diagnostic targets that seed subsequent SFT/RL replay batches.
3. **Training stack boundary:** Use `TRL` (`Apache-2.0`) as the default single-GPU RL trainer in `uv` (`gpu` extra), keeping `verl` (`Apache-2.0`, Scorecard 6.1, Vulnerabilities 0/10) as a Trial option strictly for multi-GPU scaling after CVE review.

## Alternatives considered

| Option | Pros | Cons | Why not |
|---|---|---|---|
| Prompt-engineer orchestration rules only | Zero GPU training | `LOrE` demonstrates prompting and base-model scaling do not cure exploration contraction | Insufficient for 7B–27B SLMs |
| Adopt `verl` immediately as primary trainer | High multi-node throughput | Heavy Ray/FSDP operational footprint and `Vulnerabilities 0/10` Scorecard flag | Overkill for single-GPU workstation experiments; `TRL` fits `peft` + `vLLM` cleanly |

## Consequences

- Easier: Gives small open-weight models an empirical path to non-contracting multi-agent orchestration over `litemcp` tool/worker pools.
- Harder: Requires tracking per-turn rewards and branch-uniqueness metrics (`exploration_diversity`) during multi-turn rollouts.
