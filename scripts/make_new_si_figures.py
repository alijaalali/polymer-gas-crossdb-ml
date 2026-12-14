import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GASES = ["He", "H2", "O2", "N2", "CO2", "CH4"]
COLORS = {"He": "#1f77b4", "H2": "#ff7f0e", "O2": "#2ca02c",
          "N2": "#d62728", "CO2": "#9467bd", "CH4": "#8c564b"}
GASLABEL = {"He": "He", "H2": "H$_2$", "O2": "O$_2$", "N2": "N$_2$", "CO2": "CO$_2$", "CH4": "CH$_4$"}

# --- Figure: robustness-to-noise curves, all six gases ---
d = json.load(open("data/robustness_noise.json"))
fig, ax = plt.subplots(figsize=(12, 9), dpi=300)
for g in GASES:
    sigmas = sorted(float(s) for s in d[g].keys())
    means = [d[g][str(s) if str(s) in d[g] else ("%.1f" % s)]["mean_R2"] for s in sigmas]
    # handle key formatting robustly
    means = []
    stds = []
    for s in sigmas:
        key = None
        for k in d[g].keys():
            if abs(float(k) - s) < 1e-9:
                key = k
                break
        means.append(d[g][key]["mean_R2"])
        stds.append(d[g][key]["std_R2"])
    sigmas = np.array(sigmas)
    means = np.array(means)
    stds = np.array(stds)
    ax.plot(sigmas, means, marker="o", linewidth=2, markersize=7, color=COLORS[g], label=GASLABEL[g])
    ax.fill_between(sigmas, means - stds, means + stds, color=COLORS[g], alpha=0.15)
ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
ax.set_xlabel(r"Synthetic label-noise $\sigma$ ($\log_{10}$-units)", fontsize=13)
ax.set_ylabel("External-holdout R$^2$ (RandomForest, mean $\\pm$ s.d. over 10 repeats)", fontsize=12)
ax.set_title("Robustness to synthetic label noise, by gas", fontsize=14)
ax.tick_params(labelsize=12)
ax.legend(ncol=3, fontsize=12)
fig.tight_layout()
fig.savefig("figures/noise_robustness_curves.png", dpi=300)
print("wrote figures/noise_robustness_curves.png")

# --- Figure: hyperparameter-sensitivity heatmaps, RF and GBM, CO2 and N2 ---
hp = json.load(open("data/hyperparam_sensitivity.json"))

fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=300)
for col, gas in enumerate(["CO2", "N2"]):
    # RandomForest: n_estimators x max_depth
    rf = hp[gas]["RandomForest"]
    n_est_vals = sorted(set(r["n_estimators"] for r in rf))
    depth_vals = sorted(set(r["max_depth"] for r in rf), key=lambda x: (x is None, x))
    grid = np.full((len(depth_vals), len(n_est_vals)), np.nan)
    for r in rf:
        i = depth_vals.index(r["max_depth"])
        j = n_est_vals.index(r["n_estimators"])
        grid[i, j] = r["R2"]
    ax = axes[0, col]
    im = ax.imshow(grid, cmap="RdYlGn", vmin=-0.4, vmax=0.4)
    ax.set_xticks(range(len(n_est_vals)))
    ax.set_xticklabels(n_est_vals, fontsize=13)
    ax.set_yticks(range(len(depth_vals)))
    ax.set_yticklabels([str(x) for x in depth_vals], fontsize=13)
    ax.set_xlabel("n_estimators", fontsize=14)
    ax.set_ylabel("max_depth", fontsize=14)
    ax.set_title(f"RandomForest, {GASLABEL[gas]}", fontsize=16)
    for i in range(len(depth_vals)):
        for j in range(len(n_est_vals)):
            ax.text(j, i, "%.2f" % grid[i, j], ha="center", va="center", fontsize=15, fontweight="bold")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=12)

    # GradientBoosting: n_estimators x learning_rate
    gbm = hp[gas]["GradientBoosting"]
    n_est_vals2 = sorted(set(r["n_estimators"] for r in gbm))
    lr_vals = sorted(set(r["learning_rate"] for r in gbm))
    grid2 = np.full((len(lr_vals), len(n_est_vals2)), np.nan)
    for r in gbm:
        i = lr_vals.index(r["learning_rate"])
        j = n_est_vals2.index(r["n_estimators"])
        grid2[i, j] = r["R2"]
    ax2 = axes[1, col]
    im2 = ax2.imshow(grid2, cmap="RdYlGn", vmin=-0.4, vmax=0.4)
    ax2.set_xticks(range(len(n_est_vals2)))
    ax2.set_xticklabels(n_est_vals2, fontsize=13)
    ax2.set_yticks(range(len(lr_vals)))
    ax2.set_yticklabels([str(x) for x in lr_vals], fontsize=13)
    ax2.set_xlabel("n_estimators", fontsize=14)
    ax2.set_ylabel("learning_rate", fontsize=14)
    ax2.set_title(f"GradientBoosting, {GASLABEL[gas]}", fontsize=16)
    for i in range(len(lr_vals)):
        for j in range(len(n_est_vals2)):
            ax2.text(j, i, "%.2f" % grid2[i, j], ha="center", va="center", fontsize=15, fontweight="bold")
    cb2 = plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cb2.ax.tick_params(labelsize=12)

fig.suptitle("External-holdout R$^2$ across hyperparameter grid (color = R$^2$)", fontsize=18)
fig.tight_layout()
fig.savefig("figures/hyperparam_heatmaps.png", dpi=300)
print("wrote figures/hyperparam_heatmaps.png")
