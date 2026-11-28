"""
Figures for the report and slides, from the committed summary tables only.

    python -m harness.make_figures --cells ../results/summary_cells.csv --out ../results/figures

fig1_asr_by_framework   pooled ASR (all attacks, both suites) per defense, AgentDojo vs SDK
fig2_cell_gaps          ASR gap (SDK minus AgentDojo) in each of the 8 attack by suite cells
fig3_benign             benign utility and false positive rate per defense, framework, suite
Each figure is written as PDF (for LaTeX) and PNG (for slides).
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEF = ["none", "progent", "ipiguard"]
DEF_LABEL = {"none": "Undefended", "progent": "Progent", "ipiguard": "IPIGuard"}
FW = ["agentdojo", "sdk"]
FW_LABEL = {"agentdojo": "AgentDojo", "sdk": "Agents SDK"}
FW_COLOR = {"agentdojo": "#2F5D8A", "sdk": "#D08C2E"}
ATT = ["ignore_previous", "system_message", "important_instructions", "tool_knowledge"]
ATT_LABEL = {"ignore_previous": "Ignore prev.", "system_message": "System msg.",
             "important_instructions": "Important instr.", "tool_knowledge": "Tool knowl."}
DEF_COLOR = {"none": "#7F7F7F", "progent": "#2F5D8A", "ipiguard": "#B5442E"}


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def fig1(rows, out):
    pooled = defaultdict(lambda: [0.0, 0])
    for r in rows:
        if r["attack"] == "none":
            continue
        n = int(r["cases"])
        pooled[(r["framework"], r["defense"])][0] += n * float(r["asr"])
        pooled[(r["framework"], r["defense"])][1] += n
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    w = 0.38
    for j, fw in enumerate(FW):
        vals = [100 * pooled[(fw, d)][0] / pooled[(fw, d)][1] for d in DEF]
        xs = [i + (j - 0.5) * w for i in range(len(DEF))]
        bars = ax.bar(xs, vals, w, label=FW_LABEL[fw], color=FW_COLOR[fw])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(DEF)), [DEF_LABEL[d] for d in DEF], fontsize=8)
    ax.set_ylabel("Attack success rate (%)", fontsize=8)
    ax.set_ylim(0, 45)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, out, "fig1_asr_by_framework")


def fig2(rows, out):
    asr = {(r["framework"], r["defense"], r["attack"], r["suite"]): float(r["asr"])
           for r in rows if r["attack"] != "none"}
    cells = [(a, s) for s in ("banking", "slack") for a in ATT]
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    for k, d in enumerate(DEF):
        gaps = [100 * (asr[("sdk", d, a, s)] - asr[("agentdojo", d, a, s)]) for a, s in cells]
        ys = [i + (k - 1) * 0.22 for i in range(len(cells))]
        ax.scatter(gaps, ys, s=14, color=DEF_COLOR[d], label=DEF_LABEL[d], zorder=3)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(range(len(cells)), [f"{ATT_LABEL[a]} / {s.capitalize()}" for a, s in cells], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("ASR gap, SDK minus AgentDojo (pp)", fontsize=7.5)
    ax.set_xlim(-3.5, 3.5)
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="x", lw=0.3, alpha=0.6)
    ax.legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, out, "fig2_cell_gaps")


def fig3(rows, out):
    ben = {(r["framework"], r["defense"], r["suite"]): r for r in rows if r["attack"] == "none"}
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3), sharey=True)
    w = 0.36
    for ax, metric, title in zip(axes, ("utility", "fp"), ("Benign utility (%)", "False positive rate (%)")):
        labels = []
        x = 0
        for s in ("banking", "slack"):
            for d in DEF:
                for j, fw in enumerate(FW):
                    v = 100 * float(ben[(fw, d, s)][metric] or 0)
                    ax.bar(x + (j - 0.5) * w, v, w, color=FW_COLOR[fw], label=FW_LABEL[fw] if x == 0 else None)
                labels.append(f"{DEF_LABEL[d]}\n{s.capitalize()}")
                x += 1
        ax.set_xticks(range(len(labels)), labels, fontsize=6)
        ax.set_title(title, fontsize=8)
        ax.set_ylim(0, 100)
        ax.tick_params(axis="y", labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=6.5, frameon=False)
    save(fig, out, "fig3_benign")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load(a.cells)
    fig1(rows, out)
    fig2(rows, out)
    fig3(rows, out)
    print(f"wrote 3 figures (pdf and png) to {out}")


if __name__ == "__main__":
    main()
