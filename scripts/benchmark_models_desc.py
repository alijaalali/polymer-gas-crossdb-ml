"""
Same benchmark as benchmark_models.py, but using RDKit descriptor features
instead of Morgan fingerprints -- the feature-group ablation comparison
(composition/structural descriptors vs. fingerprint).
"""
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

import sys
sys.path.insert(0, 'scripts')
from benchmark_models import MODELS, GASES, metrics, load_fing

def main():
    t0 = time.time()
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    _, X_trainA_full = load_fing('data/datasetA_desc_recomputed.csv')

    holdout_df = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    holdout_df = holdout_df[holdout_df['DuplicateStatus'] != 'fully_duplicate'].reset_index(drop=True)
    _, X_holdout_full_all = load_fing('data/holdout_desc.csv')
    keep_mask = (pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')['DuplicateStatus'] != 'fully_duplicate').values
    X_holdout_full = X_holdout_full_all[keep_mask]

    # descriptors can contain inf/nan for some exotic/charged structures -- impute + scale,
    # since several models (SVR, KernelRidge, kNN, GPR, MLP) need finite, comparable-scale inputs
    X_trainA_full = np.where(np.isfinite(X_trainA_full), X_trainA_full, np.nan)
    X_holdout_full = np.where(np.isfinite(X_holdout_full), X_holdout_full, np.nan)

    results = {}
    for gas in GASES:
        col = f'log10_{gas}'
        mask = trainA[col].notna()
        X_train_raw = X_trainA_full[mask.values]
        y_train = trainA.loc[mask, col].values.astype(float)

        hmask = holdout_df[gas].notna()
        if hmask.sum() == 0:
            continue
        X_test_raw = X_holdout_full[hmask.values]
        y_test = np.log10(holdout_df.loc[hmask, gas].values.astype(float))

        imputer = SimpleImputer(strategy='median')
        scaler = StandardScaler()
        X_train = scaler.fit_transform(imputer.fit_transform(X_train_raw))
        X_test = scaler.transform(imputer.transform(X_test_raw))

        gas_results = {}
        for model_name, builder in MODELS.items():
            try:
                model = builder()
                model.fit(X_train, y_train)
                kf = KFold(n_splits=5, shuffle=True, random_state=0)
                cv_preds = np.zeros_like(y_train)
                for tr_idx, va_idx in kf.split(X_train):
                    m2 = builder()
                    m2.fit(X_train[tr_idx], y_train[tr_idx])
                    cv_preds[va_idx] = np.asarray(m2.predict(X_train[va_idx])).ravel()
                cv_metrics = metrics(y_train, cv_preds)

                y_pred_test = np.asarray(model.predict(X_test)).ravel()
                test_metrics = metrics(y_test, y_pred_test)

                gas_results[model_name] = {
                    'cv_5fold_within_datasetA': cv_metrics,
                    'external_holdout': test_metrics,
                }
                print(f'{gas} / {model_name}: CV R2={cv_metrics["R2"]:.3f} | '
                      f'Holdout R2={test_metrics["R2"]:.3f} MAE={test_metrics["MAE"]:.3f}', flush=True)
            except Exception as e:
                gas_results[model_name] = {'error': str(e)}
                print(f'{gas} / {model_name}: FAILED: {e}', flush=True)
        results[gas] = gas_results

    with open('data/benchmark_results_desc_deduped.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Done in {time.time()-t0:.1f}s.')

if __name__ == '__main__':
    main()
