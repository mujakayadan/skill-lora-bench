"""Generate publication-grade matplotlib figures from v2 paper-sweep scorecards."""

from __future__ import annotations

import json
from pathlib import Path

# Optional plotting deps installed on demand via `uv run --with matplotlib --with numpy`.
import matplotlib.pyplot as plt  # ty: ignore[import-not-found]
import numpy as np  # ty: ignore[import-not-found]

plt.rcParams["pdf.use14corefonts"] = True

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = REPO_ROOT / "results" / "paper-sweep-v2"
OUT = Path(__file__).resolve().parent

ARM_ORDER = [
    "full-prompt",
    "rag-bm25",
    "moe-prompt",
    "moe-lora-sft",
    "moe-lora-hybrid",
    "moe-lora-rl",
    "orch-lora-hybrid",
]
ARM_LABELS = {
    "full-prompt": "Full Prompt",
    "rag-bm25": "RAG-BM25",
    "moe-prompt": "MoE Prompt",
    "moe-lora-sft": "MoE LoRA SFT (promptless)",
    "moe-lora-hybrid": "MoE LoRA Hybrid",
    "moe-lora-rl": "MoE LoRA RL (Dense GRPO)",
    "orch-lora-hybrid": "Orch-LM LoRA Hybrid",
}
ARM_SHORT = {
    "full-prompt": "Full\nPrompt",
    "rag-bm25": "RAG\nBM25",
    "moe-prompt": "MoE\nPrompt",
    "moe-lora-sft": "LoRA\nSFT",
    "moe-lora-hybrid": "LoRA\nHybrid",
    "moe-lora-rl": "LoRA\nRL",
    "orch-lora-hybrid": "Orch-LM\nHybrid",
}
ARM_COLORS = {
    "full-prompt": "#4C566A",
    "rag-bm25": "#D08770",
    "moe-prompt": "#5E81AC",
    "moe-lora-sft": "#BF616A",
    "moe-lora-hybrid": "#2AA198",
    "moe-lora-rl": "#6C5CE7",
    "orch-lora-hybrid": "#108A68",
}
ARM_MARKERS = {
    "full-prompt": "s",
    "rag-bm25": "D",
    "moe-prompt": "^",
    "moe-lora-sft": "X",
    "moe-lora-hybrid": "o",
    "moe-lora-rl": "*",
    "orch-lora-hybrid": "P",
}


def load_data() -> dict[str, dict[str, dict]]:
    data: dict[str, dict[str, dict]] = {}
    for scale in ("v2_7b", "v2_3b"):
        data[scale] = {}
        for sl in ("test_id_full", "test_id_composite", "test_churn_full"):
            p = ROOT / scale / sl / "report_summary.json"
            data[scale][sl] = json.loads(p.read_text(encoding="utf-8"))["arms"]
        data[scale]["id_nogate"] = json.loads(
            (ROOT / scale / "test_id_nogate_summary.json").read_text(encoding="utf-8")
        )["arms"]["moe-lora-hybrid"]
        data[scale]["churn_nogate"] = json.loads(
            (ROOT / scale / "test_churn_nogate_summary.json").read_text(encoding="utf-8")
        )["arms"]["moe-lora-hybrid"]
    return data


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_pareto(data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), sharey=True)
    titles = {
        "v2_7b": "Qwen2.5-7B-Instruct (Held-Out ID v2, 48 cases \u00d7 3 seeds)",
        "v2_3b": "Qwen2.5-3B-Instruct (Held-Out ID v2, 48 cases \u00d7 3 seeds)",
    }
    offsets_by_scale = {
        "v2_7b": {
            "full-prompt": (-52, 14),
            "rag-bm25": (6, -26),
            "moe-prompt": (-66, 12),
            "moe-lora-sft": (10, 4),
            "moe-lora-hybrid": (10, -16),
            "moe-lora-rl": (-16, 12),
            "orch-lora-hybrid": (-62, -26),
        },
        "v2_3b": {
            "full-prompt": (-52, 14),
            "rag-bm25": (6, -26),
            "moe-prompt": (-62, 12),
            "moe-lora-sft": (10, 4),
            "moe-lora-hybrid": (10, -18),
            "moe-lora-rl": (-16, 12),
            "orch-lora-hybrid": (-68, 8),
        },
    }

    for ax, scale in zip(axes, ("v2_7b", "v2_3b"), strict=True):
        arms = data[scale]["test_id_full"]
        for arm in ARM_ORDER:
            a = arms[arm]
            tok = a["input_tokens_mean"]
            pr = a["pass_rate_mean"] * 100.0
            size = 185 if arm == "moe-lora-rl" else 95
            ax.scatter(
                tok,
                pr,
                color=ARM_COLORS[arm],
                marker=ARM_MARKERS[arm],
                s=size,
                zorder=4,
                edgecolors="white",
                linewidths=0.9,
            )
            dx, dy = offsets_by_scale[scale][arm]
            ax.annotate(
                f"{ARM_SHORT[arm].replace(chr(10), ' ')}\n({pr:.1f}%)",
                (tok, pr),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.6,
                color=ARM_COLORS[arm],
                fontweight="bold" if arm in ("moe-lora-rl", "orch-lora-hybrid") else "normal",
                arrowprops={"arrowstyle": "-", "color": ARM_COLORS[arm], "lw": 0.6, "alpha": 0.55},
            )
        ax.set_xscale("log")
        ax.set_xlim(30, 32000)
        ax.set_ylim(0, 112)
        ax.set_xlabel("Mean Input Tokens (log scale)")
        ax.set_title(titles[scale])
        ax.axvspan(30, 600, color="#2AA198", alpha=0.06, zorder=1)
        ax.text(
            38,
            6,
            "Compressed-context\nregime (<600 tok)",
            fontsize=7.5,
            color="#2AA198",
            style="italic",
        )

    axes[0].set_ylabel("Held-Out Pass Rate (%)")
    fig.suptitle(
        "Accuracy\u2013Context Pareto Frontier (v2 Suite, 7 Arms Across 7B and 3B)",
        fontsize=11.4,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"pass_vs_tokens.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_ttft_and_policy(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    x = np.arange(len(ARM_ORDER))
    w = 0.36
    ttft_7b = [data["v2_7b"]["test_id_full"][a]["ttft_ms_mean"] for a in ARM_ORDER]
    ttft_3b = [data["v2_3b"]["test_id_full"][a]["ttft_ms_mean"] for a in ARM_ORDER]

    b1 = ax1.bar(x - w / 2, ttft_7b, w, color="#5E81AC", label="Qwen2.5-7B")
    b2 = ax1.bar(x + w / 2, ttft_3b, w, color="#2AA198", label="Qwen2.5-3B")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels([ARM_SHORT[a] for a in ARM_ORDER])
    ax1.set_ylabel("Streaming TTFT (ms)")
    ax1.set_ylim(0, 92)
    ax1.set_title("(a) Streaming Time-to-First-Token (Held-Out ID v2)")
    ax1.legend(frameon=False, loc="upper right")

    # Panel (b): Policy violations (incl. gate-free ablation) & Routing F1 (7B)
    cats = ["RAG\nBM25", "Hybrid\n(No Gate)", "Lexical\nlitemcp", "Orch-LM\n(7B)", "Orch-LM\n(3B)"]
    rx = np.arange(len(cats))
    pvr_id = [
        data["v2_7b"]["test_id_full"]["rag-bm25"]["policy_violation_rate"] * 100.0,
        data["v2_7b"]["id_nogate"]["policy_violation_rate"] * 100.0,
        0.0,
        0.0,
        0.0,
    ]
    pvr_ch = [
        data["v2_7b"]["test_churn_full"]["rag-bm25"]["policy_violation_rate"] * 100.0,
        data["v2_7b"]["churn_nogate"]["policy_violation_rate"] * 100.0,
        0.0,
        0.0,
        0.0,
    ]
    f1_id = [
        data["v2_7b"]["test_id_full"]["rag-bm25"]["routing_f1_mean"] * 100.0,
        data["v2_7b"]["test_id_full"]["moe-lora-hybrid"]["routing_f1_mean"] * 100.0,
        data["v2_7b"]["test_id_full"]["moe-lora-rl"]["routing_f1_mean"] * 100.0,
        data["v2_7b"]["test_id_full"]["orch-lora-hybrid"]["routing_f1_mean"] * 100.0,
        data["v2_3b"]["test_id_full"]["orch-lora-hybrid"]["routing_f1_mean"] * 100.0,
    ]

    w2 = 0.26
    ax2.bar(rx - w2, pvr_id, w2, color="#BF616A", label="Policy Violations (ID)")
    ax2.bar(rx, pvr_ch, w2, color="#D08770", label="Policy Violations (Churn)")
    ax2.bar(rx + w2, f1_id, w2, color="#108A68", label="Routing F1 (ID)")
    for i, (v1, v2, v3) in enumerate(zip(pvr_id, pvr_ch, f1_id, strict=True)):
        ax2.text(
            i - w2,
            v1 + 1.8,
            f"{v1:.1f}%" if v1 > 0 else "0%",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#BF616A",
        )
        ax2.text(
            i,
            v2 + 1.8,
            f"{v2:.1f}%" if v2 > 0 else "0%",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#B35B40",
        )
        ax2.text(
            i + w2,
            v3 + 1.8,
            f"{v3:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#0B6B4F",
            fontweight="bold" if i >= 3 else "normal",
        )

    ax2.set_xticks(rx)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 95)
    ax2.set_title("(b) Tier-Gate Safety Ablation vs. Learned Routing F1")
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"ttft_and_policy.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_slice_heatmap(data: dict) -> None:
    cols = [
        ("v2_7b", "test_id_full", "7B\nHeld-Out ID\n(n=48)"),
        ("v2_7b", "test_id_composite", "7B\nMulti-Step\n(n=12)"),
        ("v2_7b", "test_churn_full", "7B\nOOD Churn\n(n=24)"),
        ("v2_3b", "test_id_full", "3B\nHeld-Out ID\n(n=48)"),
        ("v2_3b", "test_id_composite", "3B\nMulti-Step\n(n=12)"),
        ("v2_3b", "test_churn_full", "3B\nOOD Churn\n(n=24)"),
    ]
    mat = np.zeros((len(ARM_ORDER), len(cols)))
    for i, arm in enumerate(ARM_ORDER):
        for j, (scale, sl, _) in enumerate(cols):
            mat[i, j] = data[scale][sl][arm]["pass_rate_mean"] * 100.0

    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([c[2] for c in cols])
    ax.set_yticks(np.arange(len(ARM_ORDER)))
    ax.set_yticklabels([ARM_LABELS[a] for a in ARM_ORDER])
    ax.grid(False)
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
                fontweight="bold" if val >= 95 or val == 0 else "normal",
                fontsize=8.8,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.03)
    cbar.set_label("Pass Rate (%)")
    ax.set_title(
        "Pass Rate Across All 7 Arms \u00d7 2 Scales \u00d7 3 v2 Slices (3,024 Core Traces)"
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
    print("V2_FIGURES_GENERATED_OK")


if __name__ == "__main__":
    main()
