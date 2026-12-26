"""
Three additions requested after reviewing Salehi, Rahmani & Atashrouz, Int. J.
Hydrogen Energy 48, 33260 (2023) ("CMIS" hydrogen-storage-in-MOFs paper):

1. Per-gas train/holdout parity-plot data for the single best model per gas
   (already identified from the main benchmark), using proper 5-fold
   out-of-fold CV predictions for the "train" series (not optimistic in-sample
   predictions) and the real external holdout for the "test" series.
2. A Committee Machine Intelligence System (CMIS): a second-stage linear
   regression fit on the predictions of the top-5 models (ranked by their
   already-computed in-distribution CV R2, never by holdout score, to avoid
   any test-set leakage into model selection). Unlike the reference paper,
   the blending coefficients are fit on a held-out slice of Dataset A carved
   out at the source (Reference) level -- not on the same rows the base
   models were trained on -- to avoid the blend looking artificially strong.
3. A leverage/Williams-plot applicability-domain diagnostic: PCA-reduced
   RDKit descriptors (p=20 components, well below every gas's training n,
   unlike the full 217-descriptor or 2048-bit fingerprint sets, both of which
   are singular or near-singular at this sample size) define the hat matrix
   from the training set; holdout points are projected into the same space.
   Standardized residuals come from the same best-model predictions used in
   (1).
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
from sklearn.model_selection import KFold, train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

sys.path.insert(0, 'scripts')
from benchmark_models import MODELS, GASES, metrics, load_fing

BEST_MODEL_PER_GAS = {
    'He': 'PLS', 'H2': 'PLS', 'O2': 'Ridge',
    'N2': 'MLP', 'CO2': 'GradientBoosting', 'CH4': 'MLP',
}
N_COMMITTEE = 5
PCA_COMPONENTS = 20


def _single_threaded(model):
    for attr in ('n_jobs', 'thread_count'):
        if hasattr(model, attr):
            try:
                setattr(model, attr, 1)
            except Exception:
                pass
    return model


def load_desc(path):
    df = pd.read_csv(path)
    names = df['Name'].values
    X = df.drop(columns=['Name', 'n_components'], errors='ignore').values.astype(float)
    return names, X


def load_all():
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    _, X_trainA_fing = load_fing('data/datasetA_fing_recomputed.csv')
    _, X_trainA_desc = load_desc('data/datasetA_desc_recomputed.csv')

    holdout_df = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    holdout_df = holdout_df[holdout_df['DuplicateStatus'] != 'fully_duplicate'].reset_index(drop=True)
    keep_mask = (pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
                 ['DuplicateStatus'] != 'fully_duplicate').values

    _, X_holdout_fing_all = load_fing('data/holdout_fing.csv')
    _, X_holdout_desc_all = load_desc('data/holdout_desc.csv')
    X_holdout_fing = X_holdout_fing_all[keep_mask]
    X_holdout_desc = X_holdout_desc_all[keep_mask]
    assert X_holdout_fing.shape[0] == len(holdout_df)
    assert X_holdout_desc.shape[0] == len(holdout_df)
    return trainA, X_trainA_fing, X_trainA_desc, holdout_df, X_holdout_fing, X_holdout_desc


def rank_top5(gas):
    with open('data/benchmark_results_fing_deduped.json') as f:
        d = json.load(f)
    models = d[gas]
    ranked = sorted(
        models.items(),
        key=lambda kv: kv[1].get('cv_5fold_within_datasetA', {}).get('R2', -999),
        reverse=True,
    )
    return [m for m, _ in ranked[:N_COMMITTEE]]


def parity_and_residuals(gas, X_train, y_train, X_test, y_test):
    """5-fold out-of-fold CV predictions on train (honest, not in-sample) +
    a single fit-on-all-training-data model predicting the real holdout."""
    builder = MODELS[BEST_MODEL_PER_GAS[gas]]
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    cv_pred = np.zeros_like(y_train)
    for tr_idx, va_idx in kf.split(X_train):
        m = _single_threaded(builder())
        m.fit(X_train[tr_idx], y_train[tr_idx])
        cv_pred[va_idx] = np.asarray(m.predict(X_train[va_idx])).ravel()

    m_full = _single_threaded(builder())
    m_full.fit(X_train, y_train)
    test_pred = np.asarray(m_full.predict(X_test)).ravel()

    return {
        'model': BEST_MODEL_PER_GAS[gas],
        'train_true': y_train.tolist(),
        'train_pred_cv': cv_pred.tolist(),
        'test_true': y_test.tolist(),
        'test_pred': test_pred.tolist(),
        'train_residual_cv': (cv_pred - y_train).tolist(),
        'test_residual': (test_pred - y_test).tolist(),
    }


def committee_cmis(gas, X_train, y_train, refs, X_test, y_test):
    top5 = rank_top5(gas)
    uniq_refs = np.unique(refs)
    base_refs, blend_refs = train_test_split(uniq_refs, test_size=0.2, random_state=0)
    base_mask = np.isin(refs, base_refs)
    blend_mask = np.isin(refs, blend_refs)

    # Stage 1: fit each of the top-5 on the base-train slice only, predict on
    # the held-out blend-val slice (never seen by these base-model fits).
    blend_preds = []
    for name in top5:
        m = _single_threaded(MODELS[name]())
        m.fit(X_train[base_mask], y_train[base_mask])
        blend_preds.append(np.asarray(m.predict(X_train[blend_mask])).ravel())
    blend_X = np.column_stack(blend_preds)
    meta = LinearRegression()
    meta.fit(blend_X, y_train[blend_mask])
    blend_metrics = metrics(y_train[blend_mask], meta.predict(blend_X))

    # Stage 2: refit the top-5 on ALL of Dataset A (base+blend) for deployment,
    # predict the real external holdout, combine with the already-fitted
    # (blend-val-only) meta-model coefficients -- the meta-model itself never
    # sees the holdout or gets refit on it.
    test_preds = []
    individual_test_metrics = {}
    for name in top5:
        m = _single_threaded(MODELS[name]())
        m.fit(X_train, y_train)
        p = np.asarray(m.predict(X_test)).ravel()
        test_preds.append(p)
        individual_test_metrics[name] = metrics(y_test, p)
    test_X = np.column_stack(test_preds)
    cmis_test_pred = meta.predict(test_X)
    test_metrics = metrics(y_test, cmis_test_pred)

    return {
        'top5_models': top5,
        'meta_coefficients': meta.coef_.tolist(),
        'meta_intercept': float(meta.intercept_),
        'n_base_train': int(base_mask.sum()),
        'n_blend_val': int(blend_mask.sum()),
        'blend_val_metrics': blend_metrics,
        'external_holdout_metrics': test_metrics,
        'test_pred': cmis_test_pred.tolist(),
        'individual_test_pred': {name: p.tolist() for name, p in zip(top5, test_preds)},
        'individual_test_metrics': individual_test_metrics,
    }


def leverage_williams(gas, D_train, y_train, D_test, residual_train, residual_test):
    # RDKit descriptors can be inf/nan for some exotic/charged or very large
    # (ladder/cage) structures -- impute on train, apply to test, same
    # convention already used in scripts/benchmark_models_desc.py.
    D_train = np.where(np.isfinite(D_train), D_train, np.nan)
    D_test = np.where(np.isfinite(D_test), D_test, np.nan)
    imputer = SimpleImputer(strategy='median')
    D_train = imputer.fit_transform(D_train)
    D_test = imputer.transform(D_test)

    scaler = StandardScaler()
    D_train_s = scaler.fit_transform(D_train)
    D_test_s = scaler.transform(D_test)

    p = min(PCA_COMPONENTS, D_train_s.shape[0] - 2, D_train_s.shape[1])
    pca = PCA(n_components=p, random_state=0)
    T_train = pca.fit_transform(D_train_s)
    T_test = pca.transform(D_test_s)

    n = T_train.shape[0]
    cov_inv = np.linalg.pinv(T_train.T @ T_train)

    def hat(T):
        return np.einsum('ij,jk,ik->i', T, cov_inv, T)

    h_train = hat(T_train)
    h_test = hat(T_test)

    # V1-round fix (Major Comment 12): the classical internal studentized-residual
    # formula, denominator sqrt(MSE*(1-h_ii)), is only valid for IN-SAMPLE points,
    # where h_ii is that very point's own contribution to the fit that produced
    # the residual. An external (holdout) point was never part of the fit, so its
    # correct prediction-error-variance denominator is sqrt(MSE*(1+h*)) (e.g.
    # Draper & Smith; the reviewer's own derivation), not 1-h_ii -- the arbitrary
    # floor the previous version applied when h_ii exceeded 1 was a symptom of
    # using the wrong formula, not a real edge case requiring special handling.
    mse = float(np.mean(np.asarray(residual_train) ** 2))
    def std_resid_internal(e, h):
        denom = np.sqrt(mse * np.clip(1 - h, 1e-8, None))
        return np.asarray(e) / denom

    def std_resid_external(e, h):
        denom = np.sqrt(mse * (1 + h))
        return np.asarray(e) / denom

    R_train = std_resid_internal(residual_train, h_train)
    R_test = std_resid_external(residual_test, h_test)

    h_star = 3 * (p + 1) / n

    def classify(h, R):
        out = []
        for hi, Ri in zip(h, R):
            if abs(Ri) > 3:
                out.append('outlier')
            elif hi > h_star:
                out.append('good_high_leverage')
            else:
                out.append('valid')
        return out

    return {
        'n_pca_components': int(p),
        'n_train': int(n),
        'h_star': float(h_star),
        'mse_train_residuals': mse,
        'train_hat': h_train.tolist(),
        'train_std_resid': R_train.tolist(),
        'train_class': classify(h_train, R_train),
        'test_hat': h_test.tolist(),
        'test_std_resid': R_test.tolist(),
        'test_class': classify(h_test, R_test),
        'test_pct_outside_domain': float(np.mean(h_test > h_star) * 100),
        'test_pct_outlier': float(np.mean(np.abs(R_test) > 3) * 100),
    }


def main():
    t0 = time.time()
    trainA, X_trainA_fing, X_trainA_desc, holdout_df, X_holdout_fing, X_holdout_desc = load_all()

    parity_out = {}
    cmis_out = {}
    williams_out = {}

    for gas in GASES:
        col = f'log10_{gas}'
        mask = trainA[col].notna()
        X_train_fing = X_trainA_fing[mask.values]
        X_train_desc = X_trainA_desc[mask.values]
        y_train = trainA.loc[mask, col].values.astype(float)
        refs = trainA.loc[mask, 'Reference'].values

        hmask = holdout_df[gas].notna()
        if hmask.sum() == 0:
            continue
        X_test_fing = X_holdout_fing[hmask.values]
        X_test_desc = X_holdout_desc[hmask.values]
        y_test = np.log10(holdout_df.loc[hmask, gas].values.astype(float))

        print(f'--- {gas}: n_train={len(y_train)}, n_test={len(y_test)} ---', flush=True)

        pr = parity_and_residuals(gas, X_train_fing, y_train, X_test_fing, y_test)
        parity_out[gas] = pr
        print(f'{gas} parity/residuals done (model={pr["model"]})', flush=True)

        cm = committee_cmis(gas, X_train_fing, y_train, refs, X_test_fing, y_test)
        cmis_out[gas] = cm
        print(f'{gas} CMIS done: top5={cm["top5_models"]}, '
              f'holdout R2={cm["external_holdout_metrics"]["R2"]:.3f} '
              f'(best single model R2 for comparison with the main benchmark)', flush=True)

        wl = leverage_williams(
            gas, X_train_desc, y_train, X_test_desc,
            pr['train_residual_cv'], pr['test_residual'],
        )
        williams_out[gas] = wl
        print(f'{gas} Williams/leverage done: h*={wl["h_star"]:.4f}, '
              f'{wl["test_pct_outside_domain"]:.1f}% of holdout outside domain, '
              f'{wl["test_pct_outlier"]:.1f}% flagged outlier', flush=True)

    with open('data/parity_data.json', 'w') as f:
        json.dump(parity_out, f)
    with open('data/cmis_results.json', 'w') as f:
        json.dump(cmis_out, f, indent=2)
    with open('data/williams_leverage.json', 'w') as f:
        json.dump(williams_out, f)

    print(f'Done in {time.time()-t0:.1f}s. Wrote data/parity_data.json, '
          f'data/cmis_results.json, data/williams_leverage.json', flush=True)


if __name__ == '__main__':
    main()
