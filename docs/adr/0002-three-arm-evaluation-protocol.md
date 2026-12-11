# 0002. Standardize 3-arm multi-seed evaluation protocol

## Status

Accepted

## Context

Evaluating whether skill-to-LoRA weight distillation outperforms prompt engineering requires isolating the effect of **MoE routing** (removing irrelevant skills and MCP schemas) from the effect of **moving skills into weights** (eliminating remaining prompt tokens). Comparing full-prompt directly against weight-distilled models conflates both effects.

## Decision

Run every benchmark across three controlled arms over at least three fixed random seeds (`[11, 29, 47]`):

1. **Arm 1 (`full-prompt`)**: Full `SKILL.md` corpus and all tool schemas placed in prompt context.
2. **Arm 2 (`moe-prompt`)**: `litemcp` Decision-Model MoE router gates top-$k$ experts/tools and injects only activated `SKILL.md` prompts.
3. **Arm 3 (`moe-lora`)**: Same MoE router paired with a context-distilled LoRA adapter encoding core behavioral skills in weights, leaving only dynamic/volatile tool schemas in context.

All arms share identical `EvalCase` inputs, temperature/seed schedules, and metric collectors (`input_tokens`, `ttft_ms`, `router_latency_ms`, `routing_f1`, `pass_rate`).

## Alternatives considered

| Option | Pros | Cons | Why not |
|---|---|---|---|
| 2-arm test (`full-prompt` vs. `lora`) | Faster runs | Cannot tell whether gains come from pruning irrelevant context or weight encoding | Ambiguous causal attribution |
| Single-seed evaluation | 3x faster | High variance on borderline tool-selection and code-generation cases | Fails statistical rigor |

## Consequences

- Easier: Separates routing gains (Arm 2 vs. Arm 1) cleanly from parametric weight-baking gains (Arm 3 vs. Arm 2).
- Harder: Requires 3x inference runs per seed in benchmark campaigns.
