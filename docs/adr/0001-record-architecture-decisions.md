# 0001. Record architecture decisions under `docs/adr/`

## Status

Accepted

## Context

`skill-lora-bench` compares competing context-injection and weight-distillation strategies across local inference servers, MoE routers, and multi-seed evaluation harnesses. Engineering choices around evaluation arms, distillation methods, and dependency isolation must remain explicit and reviewable alongside code.

## Decision

Record every significant architectural decision as a numbered Markdown ADR under `docs/adr/NNNN-<decision>.md` with Status, Context, Decision, Alternatives considered, and Consequences sections. Link all ADRs in `ARCHITECTURE.md` §17.

## Alternatives considered

| Option | Pros | Cons | Why not |
|---|---|---|---|
| Inline decisions in README only | Fewer files | Lacks structured alternatives and trade-off history | Harder to audit experimental assumptions |
| External wiki or Notion | Rich formatting | Out of sync with git branches and PR reviews | Breaks single-repo reproducibility |

## Consequences

- Easier: Reviewers and future experiment runs can verify exact design boundaries and rejected alternatives in Git.
- Harder: Updating an architectural boundary requires updating its ADR in the same PR.
