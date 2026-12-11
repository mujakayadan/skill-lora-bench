# 0003. Start Arm 3 with offline context-distilled LoRAs before hypernetworks

## Status

Accepted

## Context

Two approaches exist for baking `SKILL.md` instructions into weights: (1) **offline context distillation** using `peft` + `transformers` on curated teacher trajectories, and (2) **hypernetwork / Text-to-LoRA** models that synthesize LoRA weights from arbitrary skill text in one forward pass.

## Decision

Implement Arm 3 initially using **offline context-distilled LoRA adapters** (`peft` + `transformers`) served via `vLLM` multi-LoRA, while keeping fast-changing CLI flags and safety rules in deterministic `litemcp hooks` and gated prompt context. Hypernetwork LoRA generation remains out of scope until offline distillation proves non-inferior pass rates vs. Arm 2 (`moe-prompt`).

## Alternatives considered

| Option | Pros | Cons | Why not |
|---|---|---|---|
| Train a custom Text-to-LoRA hypernetwork first | Zero-shot adapter synthesis for unseen skills | Requires large meta-training compute and complex hypernetwork architecture before validating whether weights help at all | Premature optimization before proving Arm 3 > Arm 2 |
| Multi-LoRA per individual skill (`AdapterSoup`) | Modular per-skill weights | Linear adapter merging degrades syntax when 3–5 skills fire simultaneously | Unreliable tool-call formatting |

## Consequences

- Easier: Ships an empirical Arm 3 baseline quickly using standard `peft` + `vLLM` tooling with deterministic SHA-pinned checkpoints.
- Harder: Adding or changing baked core skills requires running an offline `distill` job to produce a new adapter revision.
