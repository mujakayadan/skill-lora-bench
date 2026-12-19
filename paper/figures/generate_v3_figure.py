from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt  # ty: ignore[import-not-found]
import numpy as np  # ty: ignore[import-not-found]

plt.rcParams.update(
    {
        "pdf.use14corefonts": True,
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "figure.dpi": 200,
    }
)

OUT_DIR = Path(r"D:\Codes\skill-lora-bench\paper\figures")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

# Panel (a): Cross-family & v3 strong baselines (ID & Churn pass rate + 95% CI)
arms = [
    "full-prompt\n(APC warm)",
    "dense-rag\n(BGE)",
    "clf-lora-hybrid\n(BGE, 8ms)",
    "clf-lora-lin\n(OvR, 0.4ms)",
    "moe-lora-sft\n(routed)",
]
q7_id = [92.4, 90.3, 81.9, 81.9, 47.9]
q3_id = [86.8, 87.5, 89.6, 87.5, 44.4]
ll_id = [95.8, 91.0, 78.5, 75.0, 56.9]

x = np.arange(len(arms))
w = 0.25
b1 = ax1.bar(x - w, q7_id, w, label="Qwen2.5-7B (ID)", color="#2563eb", edgecolor="white")
b2 = ax1.bar(x, q3_id, w, label="Qwen2.5-3B (ID)", color="#0d9488", edgecolor="white")
b3 = ax1.bar(x + w, ll_id, w, label="Llama-3.1-8B (ID)", color="#d97706", edgecolor="white")

for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.2,
            f"{h:.0f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )

ax1.set_xticks(x)
ax1.set_xticklabels(arms, fontsize=8)
ax1.set_ylim(0, 112)
ax1.set_ylabel("Held-Out ID Pass Rate (%)")
ax1.set_title("(a) Cross-Family Strong Baselines & Fast Classifier Routing")
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.legend(loc="upper right", frameon=True, framealpha=0.9)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Panel (b): Public BFCL v4 (200 cases, 281 global tools) — Pass Rate vs Irrelevance Abstention
cats = ["Case Tools\n(Oracle Scope)", "BM25 Top-6\n(281 Tools)", "Dense BGE Top-6\n(281 Tools)"]
x2 = np.arange(len(cats))
w2 = 0.2
q7_pass = [45.0, 28.5, 25.5]
ll_pass = [40.5, 34.0, 38.5]
q7_abst = [90.0, 64.0, 52.0]
ll_abst = [92.0, 52.0, 50.0]

ax2.bar(x2 - 1.5 * w2, q7_pass, w2, label="Qwen2.5-7B Pass", color="#2563eb")
ax2.bar(x2 - 0.5 * w2, ll_pass, w2, label="Llama-3.1-8B Pass", color="#d97706")
ax2.bar(
    x2 + 0.5 * w2,
    q7_abst,
    w2,
    label="Qwen2.5-7B Abstain",
    color="#93c5fd",
    hatch="//",
    edgecolor="#1d4ed8",
)
ax2.bar(
    x2 + 1.5 * w2,
    ll_abst,
    w2,
    label="Llama-3.1-8B Abstain",
    color="#fcd34d",
    hatch="//",
    edgecolor="#b45309",
)

ax2.set_xticks(x2)
ax2.set_xticklabels(cats, fontsize=8)
ax2.set_ylim(0, 110)
ax2.set_ylabel("Accuracy / Abstention (%)")
ax2.set_title("(b) Public BFCL v4 (200 Cases, 281-Tool Registry)")
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.legend(loc="upper right", fontsize=7, frameon=True, framealpha=0.9)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.tight_layout()
fig.savefig(OUT_DIR / "v3_cross_family_and_bfcl.pdf", bbox_inches="tight")
fig.savefig(OUT_DIR / "v3_cross_family_and_bfcl.png", bbox_inches="tight", dpi=180)
print("SAVED v3_cross_family_and_bfcl.{pdf,png}")
