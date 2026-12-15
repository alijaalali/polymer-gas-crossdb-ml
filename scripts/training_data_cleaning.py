"""
Training-data leverage/influence check on Dataset A itself, inspired by
Jafari/Salehi/Castro Dominguez, J. Membr. Sci. 760, 126184 (2026), who
actively flag-and-remove high-leverage/high-residual TRAINING records and
refit, reporting a real before/after improvement. This is a distinct
question from this study's own holdout applicability-domain diagnostic
(scripts/committee_and_diagnostics.py's leverage_williams): that diagnostic
asks whether a HOLDOUT point is inside the training domain, and is never
used to remove holdout points (the whole point of this diagnostic is to show where the
model fails on new chemistry, not to hide it). This script instead asks whether Dataset A's own
TRAINING data has a handful of disproportionately influential records worth
flagging -- the external holdout is never touched by this cleaning step,
only used, unchanged, to re-evaluate the refit model.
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
    'N2': 'GradientBoosting', 'CO2': 'GradientBoosting', 'CH4': 'MLP',
}
PCA_COMPONENTS = 20


def load_desc(path):
    df = pd.read_csv(path)
    X = df.drop(columns=['Name', 'n_components'], errors='ignore').values.astype(float)
    return X


def load_all():
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    _, X_trainA_fing = load_fing('data/datasetA_fing_recomputed.csv')
    X_trainA_desc = load_desc('data/datasetA_desc_recomputed.csv')

    holdout_df = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    holdout_df = holdout_df[holdout_df['DuplicateStatus'] != 'fully_duplicate'].reset_index(drop=True)
    keep_mask = (pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
                 ['DuplicateStatus'] != 'fully_duplicate').values
    _, X_holdout_fing_all = load_fing('data/holdout_fing.csv')
    X_holdout_fing = X_holdout_fing_all[keep_mask]
    assert X_holdout_fing.shape[0] == len(holdout_df)
    return trainA, X_trainA_fing, X_trainA_desc, holdout_df, X_holdout_fing


def mean_of_folds_cv(builder, X, y, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=0)
    fold_metrics = []
    for tr_idx, va_idx in kf.split(X):
        m = builder()
        m.fit(X[tr_idx], y[tr_idx])
        pred = np.asarray(m.predict(X[va_idx])).ravel()
        fold_metrics.append(metrics(y[va_idx], pred))
    keys = fold_metrics[0].keys()
    return {k: float(np.mean([fm[k] for fm in fold_metrics if not np.isnan(fm[k])]))
            if any(not np.isnan(fm[k]) for fm in fold_metrics) else float('nan')
            for k in keys}


def main():
    t0 = time.time()
    trainA, X_trainA_fing, X_trainA_desc, holdout_df, X_holdout_fing = load_all()
    parity = json.load(open('data/parity_data.json'))

    out = {}
    for gas in GASES:
        col = f'log10_{gas}'
        mask = trainA[col].notna()
        X_train_fing = X_trainA_fing[mask.values]
        X_train_desc = X_trainA_desc[mask.values]
        y_train = trainA.loc[mask, col].values.astype(float)

        hmask = holdout_df[gas].notna()
        if hmask.sum() == 0:
            continue
        X_test_fing = X_holdout_fing[hmask.values]
        y_test = np.log10(holdout_df.loc[hmask, gas].values.astype(float))

        # Leverage on the TRAINING feature space only (not the holdout at all)
        D = np.where(np.isfinite(X_train_desc), X_train_desc, np.nan)
        D = SimpleImputer(strategy='median').fit_transform(D)
        D_s = StandardScaler().fit_transform(D)
        p = min(PCA_COMPONENTS, D_s.shape[0] - 2, D_s.shape[1])
        T = PCA(n_components=p, random_state=0).fit_transform(D_s)
        n = T.shape[0]
        cov_inv = np.linalg.pinv(T.T @ T)
        h = np.einsum('ij,jk,ik->i', T, cov_inv, T)
        h_star = 3 * (p + 1) / n

        residual_cv = np.array(parity[gas]['train_residual_cv'])
        mse = float(np.mean(residual_cv ** 2))
        R = residual_cv / np.sqrt(mse * np.clip(1 - h, 0.01, None))

        flagged = (h > h_star) | (np.abs(R) > 3)
        n_flagged = int(flagged.sum())
        keep = ~flagged

        builder = MODELS[BEST_MODEL_PER_GAS[gas]]

        # Before: already computed in benchmark_results_fing_deduped.json for this
        # model/gas -- recompute here too (cheap) so this file is self-contained.
        before_cv = mean_of_folds_cv(builder, X_train_fing, y_train)
        m_before = builder()
        m_before.fit(X_train_fing, y_train)
        before_holdout = metrics(y_test, np.asarray(m_before.predict(X_test_fing)).ravel())

        # After: refit on the cleaned training set only; the external holdout
        # itself is never touched by this cleaning step.
        X_train_fing_clean = X_train_fing[keep]
        y_train_clean = y_train[keep]
        after_cv = mean_of_folds_cv(builder, X_train_fing_clean, y_train_clean)
        m_after = builder()
        m_after.fit(X_train_fing_clean, y_train_clean)
        after_holdout = metrics(y_test, np.asarray(m_after.predict(X_test_fing)).ravel())

        out[gas] = {
            'model': BEST_MODEL_PER_GAS[gas],
            'n_train': int(n), 'n_pca_components': int(p), 'h_star': float(h_star),
            'n_flagged': n_flagged, 'pct_flagged': float(n_flagged / n * 100),
            'before_cv_mean_of_folds': before_cv,
            'before_external_holdout': before_holdout,
            'after_cv_mean_of_folds': after_cv,
            'after_external_holdout': after_holdout,
        }
        print(f'{gas} ({BEST_MODEL_PER_GAS[gas]}): {n_flagged}/{n} ({n_flagged/n*100:.1f}%) '
              f'training records flagged | CV R2 mean-of-folds before={before_cv["R2"]:.3f} '
              f'after={after_cv["R2"]:.3f} | Holdout R2 before={before_holdout["R2"]:.3f} '
              f'after={after_holdout["R2"]:.3f}', flush=True)

    with open('data/training_leverage_cleaning.json', 'w') as f:
        json.dump(out, f, indent=2)
    print(f'Done in {time.time()-t0:.1f}s. Wrote data/training_leverage_cleaning.json')


if __name__ == '__main__':
    main()
