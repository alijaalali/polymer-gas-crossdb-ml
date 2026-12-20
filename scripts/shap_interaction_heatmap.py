"""
Pairwise SHAP interaction-value heatmap for CO2, the gas this paper's own
text already flags as the focus of greatest practical relevance (carbon
capture) and the cleanest point-estimate failure. Top-10 features reuse
the same ranking already computed by scripts/shap_analysis.py (saved in
data/shap_top_features.json), so this is a direct extension of the
existing SHAP summary figure, not a new attribution exercise.

Exact pairwise SHAP interaction values are O(T * L * D^2) per sample; the
full GradientBoostingRegressor used for the headline SHAP ranking does not
expose shap_interaction_values() directly through TreeExplainer at
tractable cost for its default (unbounded) tree depth, so we fit a
depth-capped, otherwise identical gradient-boosting model (max_depth=3,
explicit, vs. the default's deeper trees) solely for this interaction
computation, on the full external-holdout set (only 183-191 rows per gas,
small enough that no further subsampling is needed). This does not change
the model used for the headline SHAP ranking or anywhere else in the
paper.
"""
import sys
import os
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
import shap

sys.path.insert(0, "scripts")
from benchmark_models import load_fing

plt.rcParams.update({"font.size": 9})

GAS = "CO2"

trainA = pd.read_csv("data/barnett_datasetA_imputed_all.csv")
_, X_trainA_full = load_fing("data/datasetA_desc_recomputed.csv")
desc_df = pd.read_csv("data/datasetA_desc_recomputed.csv")
feature_names = [c for c in desc_df.columns if c != "Name"]

holdout_df = pd.read_csv("data/holdout_literature_extracted_with_dupstatus.csv")
holdout_df = holdout_df[holdout_df["DuplicateStatus"] != "fully_duplicate"].reset_index(drop=True)
_, X_holdout_full_all = load_fing("data/holdout_desc.csv")
keep_mask = (pd.read_csv("data/holdout_literature_extracted_with_dupstatus.csv")["DuplicateStatus"] != "fully_duplicate").values
X_holdout_full = X_holdout_full_all[keep_mask]

X_trainA_full = np.where(np.isfinite(X_trainA_full), X_trainA_full, np.nan)
X_holdout_full = np.where(np.isfinite(X_holdout_full), X_holdout_full, np.nan)

col = f"log10_{GAS}"
mask = trainA[col].notna()
X_train_raw = X_trainA_full[mask.values]
y_train = trainA.loc[mask, col].values.astype(float)

hmask = holdout_df[GAS].notna()
X_test_raw = X_holdout_full[hmask.values]

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()
X_train = scaler.fit_transform(imputer.fit_transform(X_train_raw))
X_test = scaler.transform(imputer.transform(X_test_raw))

with open("data/shap_top_features.json") as f:
    shap_top = json.load(f)
top10_names = [name for name, _ in shap_top[GAS]["top_features_by_mean_abs_shap"][:10]]
top10_idx = [feature_names.index(n) for n in top10_names]

model = GradientBoostingRegressor(random_state=0, max_depth=3)
model.fit(X_train, y_train)

explainer = shap.TreeExplainer(model)
inter = explainer.shap_interaction_values(X_test)

inter_sub = inter[:, top10_idx, :][:, :, top10_idx]
mean_abs_inter = np.abs(inter_sub).mean(axis=0)

labels = top10_names
inter_df = pd.DataFrame(mean_abs_inter, index=labels, columns=labels)
inter_df.to_csv(f"data/shap_interaction_top10_{GAS}.csv")
print(inter_df.round(4).to_string())

fig, ax = plt.subplots(figsize=(8.5, 7.5))
im = ax.imshow(mean_abs_inter, cmap="viridis")
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=8)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, f"{mean_abs_inter[i, j]:.3f}", ha="center", va="center", fontsize=7,
                color="white" if mean_abs_inter[i, j] < mean_abs_inter.max() * 0.6 else "black")
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Mean |SHAP interaction value| (log$_{10}$ Barrer)", fontsize=9)
ax.set_title(f"SHAP pairwise feature-interaction strength, top-10 features\n"
             f"{GAS}, gradient-boosting (RDKit descriptors), external holdout ($n$={hmask.sum()})",
             fontsize=10)
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/shap_interaction_CO2.png", dpi=220, bbox_inches="tight")
plt.close(fig)
print("wrote figures/shap_interaction_CO2.png")
