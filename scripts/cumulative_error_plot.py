"""
Cumulative-frequency-of-error plot (empirical CDF of absolute error, log10
permeability units) for the same per-gas gradient-boosting model used
throughout the SHAP/attribution analysis, comparing in-distribution
cross-validated error against the real external-holdout error for every
gas. This puts the already-reported headline R^2 drop (Table 1) at the
level of the full error distribution rather than one summary number per
gas/condition.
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
from sklearn.model_selection import KFold

sys.path.insert(0, "scripts")
from benchmark_models import GASES, load_fing

plt.rcParams.update({"font.size": 9})

trainA = pd.read_csv("data/barnett_datasetA_imputed_all.csv")
_, X_trainA_full = load_fing("data/datasetA_desc_recomputed.csv")
holdout_df = pd.read_csv("data/holdout_literature_extracted_with_dupstatus.csv")
holdout_df = holdout_df[holdout_df["DuplicateStatus"] != "fully_duplicate"].reset_index(drop=True)
_, X_holdout_full_all = load_fing("data/holdout_desc.csv")
keep_mask = (pd.read_csv("data/holdout_literature_extracted_with_dupstatus.csv")["DuplicateStatus"] != "fully_duplicate").values
X_holdout_full = X_holdout_full_all[keep_mask]

X_trainA_full = np.where(np.isfinite(X_trainA_full), X_trainA_full, np.nan)
X_holdout_full = np.where(np.isfinite(X_holdout_full), X_holdout_full, np.nan)

RNG_SEED = 0
summary = {}
cdf_data = {}

for gas in GASES:
    col = f"log10_{gas}"
    mask = trainA[col].notna()
    X_train_raw = X_trainA_full[mask.values]
    y_train = trainA.loc[mask, col].values.astype(float)

    hmask = holdout_df[gas].notna()
    if hmask.sum() == 0:
        continue
    X_test_raw = X_holdout_full[hmask.values]
    y_test = np.log10(holdout_df.loc[hmask, gas].values.astype(float))

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(imputer.fit_transform(X_train_raw))
    X_test = scaler.transform(imputer.transform(X_test_raw))

    # In-distribution: 5-fold CV absolute errors (pooled out-of-fold predictions)
    kf = KFold(n_splits=5, shuffle=True, random_state=RNG_SEED)
    oof_pred = np.zeros_like(y_train)
    for tr_idx, te_idx in kf.split(X_train):
        m = GradientBoostingRegressor(random_state=0)
        m.fit(X_train[tr_idx], y_train[tr_idx])
        oof_pred[te_idx] = m.predict(X_train[te_idx])
    abs_err_indist = np.abs(y_train - oof_pred)

    # External holdout: fit on all of Dataset A, predict the real holdout
    model = GradientBoostingRegressor(random_state=0)
    model.fit(X_train, y_train)
    pred_holdout = model.predict(X_test)
    abs_err_holdout = np.abs(y_test - pred_holdout)

    cdf_data[gas] = {"indist": abs_err_indist.tolist(), "holdout": abs_err_holdout.tolist()}
    summary[gas] = {
        "n_indist": len(abs_err_indist), "n_holdout": len(abs_err_holdout),
        "MAE_indist": float(abs_err_indist.mean()), "MAE_holdout": float(abs_err_holdout.mean()),
        "p90_indist": float(np.percentile(abs_err_indist, 90)),
        "p90_holdout": float(np.percentile(abs_err_holdout, 90)),
    }
    print(f"{gas}: indist MAE={summary[gas]['MAE_indist']:.3f}, holdout MAE={summary[gas]['MAE_holdout']:.3f}")

with open("data/cumulative_error_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# Figure: 2x3 grid, one panel per gas
fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
for ax, gas in zip(axes.flat, GASES):
    if gas not in cdf_data:
        ax.axis("off")
        continue
    for label, key, color in [("In-distribution (CV)", "indist", "#1f5fa8"),
                               ("External holdout", "holdout", "#c0392b")]:
        errs = np.array(cdf_data[gas][key])
        x = np.sort(errs)
        y = np.arange(1, len(x) + 1) / len(x) * 100
        ax.plot(x, y, lw=1.8, color=color, label=label)
    ax.set_title(gas, fontsize=10)
    ax.set_xlabel("Abs. error ($\\log_{10}$ Barrer)", fontsize=8)
    ax.set_ylabel("Cumulative %", fontsize=8)
    ax.set_xlim(0, 3.0)
    for ref in [70, 90]:
        ax.axhline(ref, color="gray", lw=0.6, ls=":")
    ax.tick_params(labelsize=7.5)
    if gas == GASES[0]:
        ax.legend(fontsize=7, loc="lower right", frameon=True, edgecolor="black")
fig.suptitle("Cumulative error frequency, gradient-boosting model, RDKit descriptors\n"
             "(x-axis capped at 3.0 log$_{10}$ Barrer; a small tail of larger outliers extends beyond this for some gases)",
             fontsize=10)
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/cumulative_error_by_gas.png", dpi=220, bbox_inches="tight")
plt.close(fig)
print("wrote figures/cumulative_error_by_gas.png")
