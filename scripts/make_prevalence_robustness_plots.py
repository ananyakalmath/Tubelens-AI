#!/usr/bin/env python3
"""Publication-quality (300 DPI) plots for the prevalence-estimation
robustness experiment. Reads only the already-saved CSV/JSON produced by
scripts/run_prevalence_robustness_experiment.py -- no model, checkpoint, or
test-set access of any kind."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "experiments/prevalence_estimation/robustness_experiment"

df = pd.read_csv(OUT_DIR / "prevalence_robustness_results.csv")
metrics = json.loads((OUT_DIR / "prevalence_robustness_metrics.json").read_text())

BATCH_SIZES = [50, 100, 250, 500, 1000]
PREVALENCE_LEVELS = [0.05, 0.10, 0.20, 0.30, 0.50]
METHODS = ["Classify-and-Count", "Rogan-Gladen", "Mean probability (raw, uncalibrated)", "Saerens EM"]
METHOD_SHORT = {"Classify-and-Count": "Classify-and-Count", "Rogan-Gladen": "Rogan-Gladen",
                "Mean probability (raw, uncalibrated)": "Mean Probability", "Saerens EM": "Saerens EM"}

sim = df[df.condition_type == "simulated"].copy()
sim["prevalence_target"] = sim["prevalence_target"].astype(float)

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                      "figure.dpi": 300, "savefig.dpi": 300})

# ---------------------------------------------------------------------
# 1-4: One heatmap per method -- mean absolute RELATIVE error (%) across
#      the batch_size x prevalence grid. Infeasible cells hatched/greyed.
# ---------------------------------------------------------------------
for method in METHODS:
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    grid = np.full((len(BATCH_SIZES), len(PREVALENCE_LEVELS)), np.nan)
    for i, bs in enumerate(BATCH_SIZES):
        for j, pv in enumerate(PREVALENCE_LEVELS):
            row = sim[(sim.batch_size == bs) & (np.isclose(sim.prevalence_target, pv)) & (sim.method == method)]
            if len(row):
                grid[i, j] = row["mean_absolute_relative_error_pct"].values[0]

    masked = np.ma.masked_invalid(grid)
    cmap = plt.cm.RdYlGn_r
    cmap.set_bad(color="#cccccc")
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=30, aspect="auto")
    for i in range(len(BATCH_SIZES)):
        for j in range(len(PREVALENCE_LEVELS)):
            if np.isnan(grid[i, j]):
                ax.text(j, i, "N/A", ha="center", va="center", fontsize=8, color="black")
            else:
                ax.text(j, i, f"{grid[i, j]:.1f}%", ha="center", va="center", fontsize=8,
                         color="black" if grid[i, j] < 18 else "white")
    ax.set_xticks(range(len(PREVALENCE_LEVELS)))
    ax.set_xticklabels([f"{int(p*100)}%" for p in PREVALENCE_LEVELS])
    ax.set_yticks(range(len(BATCH_SIZES)))
    ax.set_yticklabels(BATCH_SIZES)
    ax.set_xlabel("Target batch prevalence")
    ax.set_ylabel("Batch size")
    ax.set_title(f"{method}\nMean absolute relative error (%) -- grey/N/A = infeasible\n"
                 f"(insufficient positive images in independent evaluation pool)")
    fig.colorbar(im, ax=ax, label="Mean abs. relative error (%)", shrink=0.85)
    fig.tight_layout()
    fname = f"heatmap_{METHOD_SHORT[method].lower().replace(' ', '_')}.png"
    fig.savefig(OUT_DIR / fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fname}")

# ---------------------------------------------------------------------
# 5: Overall mean PEA per method, averaged across all feasible simulated
#    conditions -- quick method-level ranking (bar chart with error bars).
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.0, 4.2))
means, stds = [], []
for method in METHODS:
    vals = sim[sim.method == method]["mean_PEA"].to_numpy()
    means.append(vals.mean())
    stds.append(vals.std())
colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
bars = ax.bar([METHOD_SHORT[m] for m in METHODS], means, yerr=stds, capsize=5, color=colors, alpha=0.85)
for b, m in zip(bars, means):
    ax.text(b.get_x() + b.get_width() / 2, m + 0.01, f"{m:.3f}", ha="center", fontsize=9)
ax.set_ylabel("Mean PEA (self-defined; = 1 - mean abs. relative error)")
ax.set_ylim(0, 1.05)
ax.set_title("Overall mean PEA per method,\naveraged across all 19 feasible simulated batch/prevalence conditions\n"
             "(error bars = std. dev. across conditions, not across repeats)")
fig.tight_layout()
fig.savefig(OUT_DIR / "method_comparison_mean_pea.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved method_comparison_mean_pea.png")

# ---------------------------------------------------------------------
# 6: Rogan-Gladen mean absolute pp error vs batch size, one line per
#    prevalence level -- illustrates whether more data stabilizes RG.
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.2, 4.4))
rg = sim[sim.method == "Rogan-Gladen"]
for pv in PREVALENCE_LEVELS:
    sub = rg[np.isclose(rg.prevalence_target, pv)].sort_values("batch_size")
    if len(sub) == 0:
        continue
    ax.plot(sub["batch_size"], sub["mean_absolute_pp_error"] * 100, marker="o", label=f"{int(pv*100)}% prevalence")
ax.set_xscale("log")
ax.set_xticks(BATCH_SIZES)
ax.set_xticklabels(BATCH_SIZES)
ax.set_xlabel("Batch size (log scale)")
ax.set_ylabel("Mean absolute percentage-point error")
ax.set_title("Rogan-Gladen: mean absolute pp error vs. batch size\n(missing points = infeasible at that batch size/prevalence combination)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "rogan_gladen_error_vs_batch_size.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved rogan_gladen_error_vs_batch_size.png")

# ---------------------------------------------------------------------
# 7: Natural-prevalence condition -- all 4 methods, abs relative error vs
#    batch size. Kept as a clearly distinct, separate plot (natural vs
#    simulated prevalence), per requirement to not conflate the two.
# ---------------------------------------------------------------------
nat = df[df.condition_type == "natural"].copy()
fig, ax = plt.subplots(figsize=(6.2, 4.4))
for method, color in zip(METHODS, colors):
    sub = nat[nat.method == method].sort_values("batch_size")
    ax.plot(sub["batch_size"], sub["mean_absolute_relative_error_pct"], marker="s", label=METHOD_SHORT[method], color=color)
ax.set_xscale("log")
ax.set_xticks(nat["batch_size"].unique())
ax.set_xticklabels(sorted(nat["batch_size"].unique()))
ax.set_xlabel("Batch size (log scale)")
ax.set_ylabel("Mean absolute relative error (%)")
ax.set_title("NATURAL prevalence condition (unconstrained, ~8% natural rate)\nMean absolute relative error vs. batch size, all 4 methods\n"
             "(distinct from the simulated/imposed-prevalence grid above)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "natural_prevalence_method_comparison.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved natural_prevalence_method_comparison.png")

print(f"\nAll plots saved to {OUT_DIR}")
