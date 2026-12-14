"""
Source-level cluster bootstrap (resampling Dataset A's own literature References,
not individual rows -- a pseudo-replication guard, since multiple rows often
share the same literature source)
for confidence intervals on each model's external-holdout performance.

For each of N_RESAMPLES bootstrap draws: resample Dataset A's unique References
with replacement (same count as the real number of references contributing to
that gas's subset), build the resampled training set from all rows whose
Reference was drawn (repeated rows if a reference is drawn more than once), fit
every model on it, and evaluate on the FIXED, real external literature holdout.
Report the empirical 2.5/97.5 percentiles as the 95% CI for each metric.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import sys
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, 'scripts')
from benchmark_models import MODELS, GASES, metrics, load_fing

# The outer Parallel(n_jobs=16) below already uses all 16 requested cores at
# the resample level. MODELS builds several estimators with n_jobs=-1 (or,
# for CatBoost, an unset thread_count that also defaults to -1/all-cores) --
# fitting those inside each of the 16 worker processes caused severe thread
# oversubscription (confirmed: resources_used.cput grew ~30x faster than
# walltime on the first run of this job, which never finished in its 8h
# walltime). Force single-threaded fits here; the outer resample-level
# parallelism is where the real concurrency should come from.
_SINGLE_THREAD_ATTRS = ('n_jobs', 'thread_count')

def _force_single_threaded(model):
    for attr in _SINGLE_THREAD_ATTRS:
        if hasattr(model, attr):
            try:
                setattr(model, attr, 1)
            except Exception:
                pass
    return model

N_RESAMPLES = 2000

def load_data():
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    _, X_trainA_full = load_fing('data/datasetA_fing_recomputed.csv')

    holdout_df = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    holdout_df = holdout_df[holdout_df['DuplicateStatus'] != 'fully_duplicate'].reset_index(drop=True)
    _, X_holdout_full_all = load_fing('data/holdout_fing.csv')
    orig_holdout = pd.read_csv('data/holdout_literature_extracted.csv')
    orig_holdout = orig_holdout[~orig_holdout['Name'].str.contains('Cytop', na=False)].reset_index(drop=True)
    keep_mask = (pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')['DuplicateStatus'] != 'fully_duplicate').values
    X_holdout_full = X_holdout_full_all[keep_mask]
    return trainA, X_trainA_full, holdout_df, X_holdout_full

def one_resample(seed, gas_data):
    """gas_data: dict gas -> (X_train, y_train, ref_array, X_test, y_test)"""
    rng = np.random.RandomState(seed)
    out = {}
    for gas, (X_train, y_train, refs, X_test, y_test) in gas_data.items():
        uniq_refs = np.unique(refs)
        n_refs = len(uniq_refs)
        drawn = rng.choice(uniq_refs, size=n_refs, replace=True)
        idx = np.concatenate([np.where(refs == r)[0] for r in drawn])
        Xb = X_train[idx]
        yb = y_train[idx]
        gas_out = {}
        for model_name, builder in MODELS.items():
            try:
                m = _force_single_threaded(builder())
                m.fit(Xb, yb)
                pred = np.asarray(m.predict(X_test)).ravel()
                met = metrics(y_test, pred)
                gas_out[model_name] = {k: met[k] for k in ('R2', 'MAE', 'RMSE', 'MAPE')}
            except Exception as e:
                gas_out[model_name] = {'R2': np.nan, 'MAE': np.nan, 'RMSE': np.nan, 'MAPE': np.nan}
        out[gas] = gas_out
    return out

def main():
    t0 = time.time()
    trainA, X_trainA_full, holdout_df, X_holdout_full = load_data()

    gas_data = {}
    for gas in GASES:
        col = f'log10_{gas}'
        mask = trainA[col].notna()
        X_train = X_trainA_full[mask.values]
        y_train = trainA.loc[mask, col].values.astype(float)
        refs = trainA.loc[mask, 'Reference'].values

        hmask = holdout_df[gas].notna()
        if hmask.sum() == 0:
            continue
        X_test = X_holdout_full[hmask.values]
        y_test = np.log10(holdout_df.loc[hmask, gas].values.astype(float))
        gas_data[gas] = (X_train, y_train, refs, X_test, y_test)
        print(f'{gas}: n_train={len(y_train)} (unique refs={len(np.unique(refs))}), n_test={len(y_test)}', flush=True)

    print(f'Starting {N_RESAMPLES} cluster-bootstrap resamples across {len(gas_data)} gases, '
          f'{len(MODELS)} models each...', flush=True)

    results = Parallel(n_jobs=16, verbose=5)(
        delayed(one_resample)(seed, gas_data) for seed in range(N_RESAMPLES)
    )

    # aggregate: dict[gas][model][metric] -> array of N_RESAMPLES values
    agg = {}
    for gas in gas_data:
        agg[gas] = {m: {k: [] for k in ('R2', 'MAE', 'RMSE', 'MAPE')} for m in MODELS}
    for res in results:
        for gas, gas_out in res.items():
            for model_name, met in gas_out.items():
                for k in ('R2', 'MAE', 'RMSE', 'MAPE'):
                    agg[gas][model_name][k].append(met[k])

    summary = {}
    for gas in agg:
        summary[gas] = {}
        for model_name in agg[gas]:
            summary[gas][model_name] = {}
            for k in ('R2', 'MAE', 'RMSE', 'MAPE'):
                arr = np.array(agg[gas][model_name][k], dtype=float)
                arr = arr[~np.isnan(arr)]
                if len(arr) == 0:
                    summary[gas][model_name][k] = None
                    continue
                summary[gas][model_name][k] = {
                    'median': float(np.median(arr)),
                    'ci_2.5': float(np.percentile(arr, 2.5)),
                    'ci_97.5': float(np.percentile(arr, 97.5)),
                    'n_valid_resamples': int(len(arr)),
                }

    import json
    with open('data/bootstrap_results_fing.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'Done in {time.time()-t0:.1f}s. Wrote data/bootstrap_results_fing.json', flush=True)

if __name__ == '__main__':
    main()
