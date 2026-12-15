"""Generate publication-grade matplotlib figures from paper-sweep scorecards."""

from __future__ import annotations

import json
from pathlib import Path

# Optional plotting deps installed on demand via `uv run --with matplotlib --with numpy`.
import matplotlib.pyplot as plt  # ty: ignore[import-not-found]
import numpy as np  # ty: ignore[import-not-found]

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = REPO_ROOT / "results" / "paper-sweep"
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)

ARM_ORDER = [
    "full-prompt",
    "rag-bm25",
    "moe-prompt",
    "moe-lora-sft",
    "moe-lora-hybrid",
    "moe-lora-rl",
]
ARM_LABELS = {
    "full-prompt": "Full Prompt",
    "rag-bm25": "RAG-BM25",
    "moe-prompt": "MoE Prompt",
    "moe-lora-sft": "MoE LoRA SFT\n(promptless)",
    "moe-lora-hybrid": "MoE LoRA Hybrid",
    "moe-lora-rl": "MoE LoRA RL",
}
ARM_SHORT = {
    "full-prompt": "Full\nPrompt",
    "rag-bm25": "RAG\nBM25",
    "moe-prompt": "MoE\nPrompt",
    "moe-lora-sft": "LoRA\nSFT",
    "moe-lora-hybrid": "LoRA\nHybrid",
    "moe-lora-rl": "LoRA\nRL",
}
ARM_COLORS = {
    "full-prompt": "#4C566A",
    "rag-bm25": "#D08770",
    "moe-prompt": "#5E81AC",
    "moe-lora-sft": "#BF616A",
    "moe-lora-hybrid": "#2AA198",
    "moe-lora-rl": "#6C5CE7",
}
ARM_MARKERS = {
    "full-prompt": "s",
    "rag-bm25": "D",
    "moe-prompt": "^",
    "moe-lora-sft": "X",
    "moe-lora-hybrid": "o",
    "moe-lora-rl": "*",
}


def load_data() -> dict[str, dict[str, dict]]:
    data: dict[str, dict[str, dict]] = {}
    for scale in ("7b", "3b"):
        data[scale] = {}
        for sl in ("test_id_full", "test_id_composite", "test_churn_full"):
            p = ROOT / scale / sl / "report_summary.json"
            data[scale][sl] = json.loads(p.read_text(encoding="utf-8"))["arms"]
    return data


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_pareto(data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True)
    titles = {
        "7b": "Qwen2.5-7B-Instruct (Held-Out ID, 24 cases \u00d7 3 seeds)",
        "3b": "Qwen2.5-3B-Instruct (Held-Out ID, 24 cases \u00d7 3 seeds)",
    }
    offsets_by_scale = {
        "7b": {
            "full-prompt": (-58, -28),
            "rag-bm25": (10, 10),
            "moe-prompt": (-78, -22),
            "moe-lora-sft": (10, 4),
            "moe-lora-hybrid": (-30, -30),
            "moe-lora-rl": (-4, 14),
        },
        "3b": {
            "full-prompt": (-54, 14),
            "rag-bm25": (10, -28),
            "moe-prompt": (-64, 12),
            "moe-lora-sft": (10, 4),
            "moe-lora-hybrid": (10, -18),
            "moe-lora-rl": (-18, 14),
        },
    }

    for ax, scale in zip(axes, ("7b", "3b"), strict=True):
        arms = data[scale]["test_id_full"]
        for arm in ARM_ORDER:
            a = arms[arm]
            tok = a["input_tokens_mean"]
            pr = a["pass_rate_mean"] * 100.0
            size = 180 if arm == "moe-lora-rl" else 90
            ax.scatter(
                tok,
                pr,
                color=ARM_COLORS[arm],
                marker=ARM_MARKERS[arm],
                s=size,
                zorder=4,
                edgecolors="white",
                linewidths=0.9,
                label=ARM_LABELS[arm].replace("\n", " "),
            )
            dx, dy = offsets_by_scale[scale][arm]
            ax.annotate(
                f"{ARM_SHORT[arm].replace(chr(10), ' ')}\n({pr:.1f}%)",
                (tok, pr),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.8,
                color=ARM_COLORS[arm],
                fontweight="bold" if arm == "moe-lora-rl" else "normal",
                arrowprops={"arrowstyle": "-", "color": ARM_COLORS[arm], "lw": 0.6, "alpha": 0.55},
            )
        ax.set_xscale("log")
        ax.set_xlim(30, 32000)
        ax.set_ylim(0, 108)
        ax.set_xlabel("Mean Input Tokens (log scale)")
        ax.set_title(titles[scale])
        ax.axvspan(30, 600, color="#2AA198", alpha=0.06, zorder=1)
        ax.text(
            42,
            6,
            "Compressed-context\nregime (<600 tok)",
            fontsize=7.5,
            color="#2AA198",
            style="italic",
        )

    axes[0].set_ylabel("Held-Out Pass Rate (%)")
    fig.suptitle(
        "Accuracy\u2013Context Pareto Frontier: Moving Skills from Prompt to LoRA Weights",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"pass_vs_tokens.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_ttft_and_policy(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    x = np.arange(len(ARM_ORDER))
    w = 0.36
    ttft_7b = [data["7b"]["test_id_full"][a]["ttft_ms_mean"] for a in ARM_ORDER]
    ttft_3b = [data["3b"]["test_id_full"][a]["ttft_ms_mean"] for a in ARM_ORDER]
    std_7b = [data["7b"]["test_id_full"][a]["ttft_ms_std"] for a in ARM_ORDER]
    std_3b = [data["3b"]["test_id_full"][a]["ttft_ms_std"] for a in ARM_ORDER]

    b1 = ax1.bar(
        x - w / 2,
        ttft_7b,
        w,
        yerr=std_7b,
        capsize=3,
        color="#5E81AC",
        label="Qwen2.5-7B",
        error_kw={"elinewidth": 0.9, "ecolor": "#2E3440"},
    )
    b2 = ax1.bar(
        x + w / 2,
        ttft_3b,
        w,
        yerr=std_3b,
        capsize=3,
        color="#2AA198",
        label="Qwen2.5-3B",
        error_kw={"elinewidth": 0.9, "ecolor": "#2E3440"},
    )
    for bars, errs in ((b1, std_7b), (b2, std_3b)):
        for bar, err in zip(bars, errs, strict=True):
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + err + 1.8,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels([ARM_SHORT[a] for a in ARM_ORDER])
    ax1.set_ylabel("Streaming TTFT (ms)")
    ax1.set_ylim(0, 112)
    ax1.set_title("(a) Streaming Time-to-First-Token (Held-Out ID)")
    ax1.legend(frameon=False, loc="upper right")

    # Panel (b): Policy violation rate & routing F1 (7B/3B identical routing)
    routed_arms = ["rag-bm25", "moe-prompt", "moe-lora-sft", "moe-lora-hybrid", "moe-lora-rl"]
    rx = np.arange(len(routed_arms))
    pvr_id = [
        (data["7b"]["test_id_full"][a]["policy_violation_rate"] or 0.0) * 100.0 for a in routed_arms
    ]
    pvr_ch = [
        (data["7b"]["test_churn_full"][a]["policy_violation_rate"] or 0.0) * 100.0
        for a in routed_arms
    ]
    f1_id = [(data["7b"]["test_id_full"][a]["routing_f1_mean"] or 0.0) * 100.0 for a in routed_arms]

    w2 = 0.26
    ax2.bar(rx - w2, pvr_id, w2, color="#BF616A", label="Policy Violations (ID)")
    ax2.bar(rx, pvr_ch, w2, color="#D08770", label="Policy Violations (Churn)")
    ax2.bar(rx + w2, f1_id, w2, color="#6C5CE7", label="Routing F1 (ID)")
    for i, (v1, v2, v3) in enumerate(zip(pvr_id, pvr_ch, f1_id, strict=True)):
        ax2.text(
            i - w2,
            v1 + 1.8,
            f"{v1:.1f}%" if v1 > 0 else "0%",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#BF616A",
        )
        ax2.text(i, v2 + 1.8, f"{v2:.0f}%", ha="center", va="bottom", fontsize=7.0, color="#B35B40")
        ax2.text(
            i + w2, v3 + 1.8, f"{v3:.1f}%", ha="center", va="bottom", fontsize=7.0, color="#5243C7"
        )

    ax2.set_xticks(rx)
    ax2.set_xticklabels([ARM_SHORT[a] for a in routed_arms])
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 88)
    ax2.set_title("(b) Tier-Gate Policy Violations vs. Routing F1")
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"ttft_and_policy.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_slice_heatmap(data: dict) -> None:
    cols = [
        ("7b", "test_id_full", "7B\nHeld-Out ID\n(n=24)"),
        ("7b", "test_id_composite", "7B\nMulti-Step\n(n=6)"),
        ("7b", "test_churn_full", "7B\nOOD Churn\n(n=12)"),
        ("3b", "test_id_full", "3B\nHeld-Out ID\n(n=24)"),
        ("3b", "test_id_composite", "3B\nMulti-Step\n(n=6)"),
        ("3b", "test_churn_full", "3B\nOOD Churn\n(n=12)"),
    ]
    mat = np.zeros((len(ARM_ORDER), len(cols)))
    for i, arm in enumerate(ARM_ORDER):
        for j, (scale, sl, _) in enumerate(cols):
            mat[i, j] = data[scale][sl][arm]["pass_rate_mean"] * 100.0

    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([c[2] for c in cols])
    ax.set_yticks(np.arange(len(ARM_ORDER)))
    ax.set_yticklabels([ARM_LABELS[a].replace("\n", " ") for a in ARM_ORDER])
    ax.grid(False)

    # Vertical divider between 7B and 3B
    ax.axvline(2.5, color="white", linewidth=2.5)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_color = "white" if val >= 62 else "#1F2937"
            ax.text(
                j,
                i,
                f"{val:.1f}%",
                ha="center",
                va="center",
                color=txt_color,
                fontweight="bold" if val >= 90 or val == 0 else "normal",
                fontsize=9.0,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.03)
    cbar.set_label("Pass Rate (%)")
    ax.set_title(
        "Pass Rate Across All 6 Arms \u00d7 2 Scales \u00d7 3 Evaluation Slices (1,296 Traces)"
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slice_heatmap.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    data = load_data()
    plot_pareto(data)
    plot_ttft_and_policy(data)
    plot_slice_heatmap(data)
    print("FIGURES_GENERATED_OK")


if __name__ == "__main__":
    main()
