# Skill LoRA Bench

3-arm empirical benchmark comparing full-prompt skills, Clef/Decision-Model MoE routing, and context-distilled Skill-to-LoRA adapters on open-weight models.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```shell
uv sync
uv run prek install
uv run pytest
uv build
```

See [AGENTS.md](AGENTS.md) for the full command reference and conventions.

## License

MIT. See [LICENSE](LICENSE).
