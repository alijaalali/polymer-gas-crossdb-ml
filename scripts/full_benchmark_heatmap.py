"""
Heatmap visualizing the full 18-model x 6-gas external-holdout R2 grid
already tabulated numerically in Supporting Information Table S2 (built
from data/benchmark_results_fing_deduped.json, Morgan-fingerprint
features). The table alone makes it hard to see model-family-level
patterns (which families fail broadly vs. narrowly, whether failure
clusters by model type rather than by gas); this is the first visual
summary of that same data.
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9})

with open("data/benchmark_results_fing_deduped.json") as f:
    d = json.load(f)

GASES = ["He", "H2", "O2", "N2", "CO2", "CH4"]
MODELS = ["OLS", "Ridge", "Lasso", "ElasticNet", "BayesianRidge", "PLS", "KernelRidge",
          "SVR", "kNN", "DecisionTree", "RandomForest", "ExtraTrees", "GradientBoosting",
          "XGBoost", "LightGBM", "CatBoost", "GaussianProcess", "MLP"]

grid = np.full((len(MODELS), len(GASES)), np.nan)
for i, model in enumerate(MODELS):
    for j, gas in enumerate(GASES):
        entry = d[gas].get(model, {})
        r2 = entry.get("external_holdout", {}).get("R2", np.nan)
        grid[i, j] = r2

# Clip for color scale only (annotations show the real, unclipped value);
# several cells are strongly negative (down to about -12), which would
# otherwise compress the entire informative 0-0.8 range into a sliver.
grid_clipped = np.clip(grid, -1.0, 1.0)

fig, ax = plt.subplots(figsize=(7.5, 9.5))
im = ax.imshow(grid_clipped, cmap="RdYlGn", vmin=-1.0, vmax=1.0, aspect="auto")
ax.set_xticks(range(len(GASES)))
ax.set_xticklabels(["He", "H$_2$", "O$_2$", "N$_2$", "CO$_2$", "CH$_4$"])
ax.set_yticks(range(len(MODELS)))
ax.set_yticklabels(MODELS)
for i in range(len(MODELS)):
    for j in range(len(GASES)):
        val = grid[i, j]
        label = f"{val:.2f}" if np.isfinite(val) else "--"
        color = "white" if (not np.isfinite(val)) or abs(grid_clipped[i, j]) > 0.6 else "black"
        ax.text(j, i, label, ha="center", va="center", fontsize=7.5, color=color)
cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
cbar.set_label("External-holdout R$^2$ (clipped to [-1, 1] for color only)", fontsize=9)
ax.set_title("External-holdout R$^2$, all 18 model families, all 6 gases\n"
             "(Morgan-fingerprint features; annotations show the real, unclipped value)", fontsize=10)
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/full_benchmark_heatmap.png", dpi=220, bbox_inches="tight")
plt.close(fig)
print("wrote figures/full_benchmark_heatmap.png")

# Quick summary: how many of 18 models go negative per gas
for j, gas in enumerate(GASES):
    n_neg = int(np.sum(grid[:, j] < 0))
    print(f"{gas}: {n_neg}/18 models negative R2 on holdout")
