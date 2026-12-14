"""
Build the CO2 SHAP feature-attribution figure directly from the saved SHAP
value matrix (shap_values_CO2.npy), using a wide single-color strip/swarm
layout per feature rather than a color-coded beeswarm. Each feature's column
in the saved matrix is identified unambiguously by matching its mean
absolute SHAP value against the stored ranking in shap_top_features.json
(exact to floating-point precision), so the ranking, magnitude, and sign
shown here are read directly from the original computed values with no
re-derivation. Per-point coloring by feature value was intentionally left
out of this version.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GAS = "CO2"

sv = np.load(f"data/shap_values_{GAS}.npy")
mean_abs = np.abs(sv).mean(axis=0)

ranked = json.load(open("data/shap_top_features.json"))[GAS]["top_features_by_mean_abs_shap"]

col_idx = []
names = []
for name, target in ranked:
    diffs = np.abs(mean_abs - target)
    j = int(np.argmin(diffs))
    assert diffs[j] < 1e-9, f"no exact match for {name}: best diff {diffs[j]}"
    col_idx.append(j)
    names.append(name)

rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(16, 8))
y_positions = np.arange(len(names))[::-1]
vmax = np.max(np.abs(sv[:, col_idx]))
sc = None
for ypos, j, name in zip(y_positions, col_idx, names):
    vals = sv[:, j]
    jitter = rng.uniform(-0.32, 0.32, size=len(vals))
    sc = ax.scatter(vals, ypos + jitter, c=vals, cmap="coolwarm", vmin=-vmax, vmax=vmax,
                     s=22, alpha=0.75, edgecolors="none")

ax.axvline(0, color="gray", linewidth=0.8)
ax.set_yticks(y_positions)
ax.set_yticklabels(names, fontsize=13)
ax.set_xlabel("SHAP value (impact on model output)", fontsize=15)
ax.tick_params(axis="x", labelsize=13)
ax.set_title(f"SHAP feature attribution, {GAS.replace('CO2','CO$_2$').replace('CH4','CH$_4$')}, "
             "gradient-boosting model on RDKit descriptors, external holdout", fontsize=14)
cb = fig.colorbar(sc, ax=ax, pad=0.01)
cb.set_label("SHAP value", fontsize=13)
cb.ax.tick_params(labelsize=11)
fig.tight_layout()
fig.savefig(f"figures/shap_summary_{GAS}.png", dpi=300)
print(f"wrote figures/shap_summary_{GAS}.png")
