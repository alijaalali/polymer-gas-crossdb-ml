"""
V1-round fix (Major Comment 12, second half): the original training_data_cleaning.py
flagged high-leverage/high-residual Dataset A rows ONCE, using leverage computed from
ALL training rows and residuals from a single global 5-fold CV, THEN evaluated
"after-cleaning" CV performance by re-splitting the already-cleaned data. Because the
flagging criterion is itself derived from the same kind of out-of-fold residual the
after-cleaning number re-evaluates, this selection step can make the reported
"after" CV R2 optimistic (selection bias: culling on the same statistic being
re-reported). This script redoes the Dataset-A "before/after" CV comparison with
cleaning performed strictly WITHIN each outer fold's own training portion, using an
inner 5-fold CV on that portion alone to get the honest residuals needed for
flagging -- the outer validation fold is never touched by the cleaning decision in
any way. The external-holdout "before/after" comparison in the main paper is
unaffected by this fix and is not rerun here, since the external holdout was never
part of the cleaning decision to begin with (training-only leverage/residuals).
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import sys
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

sys.path.insert(0, 'scripts')
from benchmark_models import MODELS, GASES, metrics, load_fing

BEST_MODEL_PER_GAS = {
    'He': 'PLS', 'H2': 'PLS', 'O2': 'Ridge',
    'N2': 'MLP', 'CO2': 'GradientBoosting', 'CH4': 'MLP',
}
PCA_COMPONENTS = 20


def load_desc(path):
    df = pd.read_csv(path)
    return df.drop(columns=['Name', 'n_components'], errors='ignore').values.astype(float)


def flag_within_fold_train(builder, X_fing_tr, X_desc_tr, y_tr, seed_offset):
    """Compute leverage + honest (inner-CV) residuals using ONLY this fold's own
    training rows, return a boolean keep-mask over those rows. Never sees the
    outer validation fold."""
    D = np.where(np.isfinite(X_desc_tr), X_desc_tr, np.nan)
    D = SimpleImputer(strategy='median').fit_transform(D)
    D_s = StandardScaler().fit_transform(D)
    p = min(PCA_COMPONENTS, D_s.shape[0] - 2, D_s.shape[1])
    T = PCA(n_components=p, random_state=0).fit_transform(D_s)
    n = T.shape[0]
    cov_inv = np.linalg.pinv(T.T @ T)
    h = np.einsum('ij,jk,ik->i', T, cov_inv, T)
    h_star = 3 * (p + 1) / n

    inner_kf = KFold(n_splits=5, shuffle=True, random_state=100 + seed_offset)
    inner_resid = np.zeros(len(y_tr))
    for itr, iva in inner_kf.split(X_fing_tr):
        m = builder()
        m.fit(X_fing_tr[itr], y_tr[itr])
        pred = np.asarray(m.predict(X_fing_tr[iva])).ravel()
        inner_resid[iva] = pred - y_tr[iva]
    mse = float(np.mean(inner_resid ** 2))
    R = inner_resid / np.sqrt(mse * np.clip(1 - h, 0.01, None))

    flagged = (h > h_star) | (np.abs(R) > 3)
    return ~flagged, float(flagged.mean() * 100)


def within_fold_cv(builder, X_fing, X_desc, y, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=0)
    fold_metrics = []
    pct_flagged_per_fold = []
    for i, (tr_idx, va_idx) in enumerate(kf.split(X_fing)):
        keep, pct_flagged = flag_within_fold_train(
            builder, X_fing[tr_idx], X_desc[tr_idx], y[tr_idx], seed_offset=i)
        pct_flagged_per_fold.append(pct_flagged)
        m = builder()
        m.fit(X_fing[tr_idx][keep], y[tr_idx][keep])
        pred = np.asarray(m.predict(X_fing[va_idx])).ravel()
        fold_metrics.append(metrics(y[va_idx], pred))
    keys = fold_metrics[0].keys()
    agg = {k: float(np.mean([fm[k] for fm in fold_metrics if not np.isnan(fm[k])]))
           if any(not np.isnan(fm[k]) for fm in fold_metrics) else float('nan')
           for k in keys}
    return agg, float(np.mean(pct_flagged_per_fold))


def main():
    t0 = time.time()
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    _, X_trainA_fing = load_fing('data/datasetA_fing_recomputed.csv')
    X_trainA_desc = load_desc('data/datasetA_desc_recomputed.csv')
    original = json.load(open('data/training_leverage_cleaning.json'))

    out = {}
    for gas in GASES:
        col = f'log10_{gas}'
        mask = trainA[col].notna()
        X_fing = X_trainA_fing[mask.values]
        X_desc = X_trainA_desc[mask.values]
        y = trainA.loc[mask, col].values.astype(float)
        builder = MODELS[BEST_MODEL_PER_GAS[gas]]

        after_cv_withinfold, pct_flagged_avg = within_fold_cv(builder, X_fing, X_desc, y)
        out[gas] = {
            'model': BEST_MODEL_PER_GAS[gas],
            'pct_flagged_avg_within_fold': pct_flagged_avg,
            'original_before_cv_mean_of_folds_R2': original[gas]['before_cv_mean_of_folds']['R2'],
            'original_after_cv_mean_of_folds_R2_global_cleaning': original[gas]['after_cv_mean_of_folds']['R2'],
            'corrected_after_cv_mean_of_folds_R2_within_fold_cleaning': after_cv_withinfold['R2'],
        }
        print(f'{gas} ({BEST_MODEL_PER_GAS[gas]}): avg {pct_flagged_avg:.1f}% flagged per fold | '
              f'before={original[gas]["before_cv_mean_of_folds"]["R2"]:.3f} | '
              f'after (global cleaning, original)={original[gas]["after_cv_mean_of_folds"]["R2"]:.3f} | '
              f'after (within-fold cleaning, corrected)={after_cv_withinfold["R2"]:.3f}', flush=True)

    with open('data/training_leverage_cleaning_withinfold.json', 'w') as f:
        json.dump(out, f, indent=2)
    print(f'Done in {time.time()-t0:.1f}s. Wrote data/training_leverage_cleaning_withinfold.json')


if __name__ == '__main__':
    main()
