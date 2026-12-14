"""
Learning-curve / sample-size scaling analysis: performance on the fixed external
literature holdout as a function of Dataset-A training-set size, subsampled at
the SOURCE (Reference) level -- not row level, same pseudo-replication guard as
the cluster bootstrap -- to distinguish "needs more data" from "genuinely
out-of-domain" failure.
"""
import sys
import json
import time
import numpy as np
import pandas as pd

sys.path.insert(0, 'scripts')
from benchmark_models import MODELS, GASES, metrics, load_fing

FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
N_REPEATS = 10
REPRESENTATIVE_MODELS = ['Ridge', 'RandomForest', 'GradientBoosting', 'MLP', 'CatBoost']

def main():
    t0 = time.time()
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    _, X_trainA_full = load_fing('data/datasetA_fing_recomputed.csv')

    holdout_df = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    holdout_df = holdout_df[holdout_df['DuplicateStatus'] != 'fully_duplicate'].reset_index(drop=True)
    _, X_holdout_full_all = load_fing('data/holdout_fing.csv')
    keep_mask = (pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')['DuplicateStatus'] != 'fully_duplicate').values
    X_holdout_full = X_holdout_full_all[keep_mask]

    results = {}
    for gas in GASES:
        col = f'log10_{gas}'
        mask = trainA[col].notna()
        X_train_full = X_trainA_full[mask.values]
        y_train_full = trainA.loc[mask, col].values.astype(float)
        refs_full = trainA.loc[mask, 'Reference'].values
        uniq_refs = np.unique(refs_full)

        hmask = holdout_df[gas].notna()
        if hmask.sum() == 0:
            continue
        X_test = X_holdout_full[hmask.values]
        y_test = np.log10(holdout_df.loc[hmask, gas].values.astype(float))

        gas_out = {m: {f: [] for f in FRACTIONS} for m in REPRESENTATIVE_MODELS}
        rng = np.random.RandomState(0)
        for frac in FRACTIONS:
            n_refs_frac = max(5, int(round(len(uniq_refs) * frac)))
            for rep in range(N_REPEATS):
                chosen_refs = rng.choice(uniq_refs, size=n_refs_frac, replace=False)
                idx = np.isin(refs_full, chosen_refs)
                Xs, ys = X_train_full[idx], y_train_full[idx]
                if len(ys) < 10:
                    continue
                for model_name in REPRESENTATIVE_MODELS:
                    try:
                        m = MODELS[model_name]()
                        m.fit(Xs, ys)
                        pred = np.asarray(m.predict(X_test)).ravel()
                        r2 = metrics(y_test, pred)['R2']
                        gas_out[model_name][frac].append(r2)
                    except Exception:
                        pass
            print(f'{gas} frac={frac}: done ({n_refs_frac} refs, n_rows~{idx.sum()})', flush=True)

        summary = {}
        for model_name in REPRESENTATIVE_MODELS:
            summary[model_name] = {}
            for frac in FRACTIONS:
                arr = np.array(gas_out[model_name][frac])
                if len(arr) == 0:
                    continue
                summary[model_name][frac] = {
                    'mean_R2': float(np.mean(arr)),
                    'std_R2': float(np.std(arr)),
                    'n_repeats': int(len(arr)),
                }
        results[gas] = summary

    with open('data/learning_curves.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Done in {time.time()-t0:.1f}s. Wrote data/learning_curves.json')

if __name__ == '__main__':
    main()
