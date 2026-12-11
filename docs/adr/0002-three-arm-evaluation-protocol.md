# 0002. Standardize 4-arm multi-seed evaluation protocol

## Status

Accepted

## Context

Evaluating whether skill-to-LoRA weight distillation and orchestration RL outperform prompt engineering requires isolating three distinct effects: **MoE routing** (removing irrelevant skills and MCP schemas), **SFT context distillation** (baking static skill habits into LoRA weights), and **multi-turn RL orchestration** (curing exploration contraction via an exploration bonus and turn-level credit assignment). Comparing full-prompt directly against an RL-trained LoRA conflates all three mechanisms.

## Decision

Run every benchmark across four controlled arms over at least three fixed random seeds (`[11, 29, 47]`):

1. **Arm 1 (`full-prompt`)**: Full `SKILL.md` corpus and all tool schemas placed in prompt context.
2. **Arm 2 (`moe-prompt`)**: `litemcp` Decision-Model MoE router gates top-$k$ experts/tools and injects only activated `SKILL.md` prompts.
3. **Arm 3 (`moe-lora-sft`)**: Same MoE router paired with an offline context-distilled SFT LoRA adapter encoding core behavioral skills in weights, leaving dynamic tool schemas in context.
4. **Arm 4 (`moe-lora-rl`)**: Stage-2 multi-turn RL (`MT-GRPO` with turn-level credit assignment and an explicit exploration bonus) initialized from Arm 3's SFT LoRA, coordinating parallel workers that return compact summaries (`ADR-0004`).

All arms share identical `EvalCase` inputs, temperature/seed schedules, and metric collectors (`input_tokens`, `ttft_ms`, `router_latency_ms`, `routing_f1`, `exploration_diversity`, `pass_rate`).

## Alternatives considered

| Option | Pros | Cons | Why not |
|---|---|---|---|
| Stop at 3 arms (`moe-lora-sft` only) | Simpler training pipeline | SFT alone cannot teach long-horizon non-redundant exploration or cure exploration contraction (`arXiv:2612.13552`) | Misses the primary scaling mechanism for small orchestrators |
| Single-seed evaluation | Faster runs | High variance on borderline tool-selection and multi-turn orchestration cases | Fails statistical rigor |

## Consequences

- Easier: Separates routing gains (Arm 2 vs. Arm 1), SFT weight-distillation gains (Arm 3 vs. Arm 2), and multi-turn RL orchestration gains (Arm 4 vs. Arm 3) cleanly.
- Harder: Requires a multi-turn simulated or live tool/worker rollout loop for Arm 4 training and evaluation.
