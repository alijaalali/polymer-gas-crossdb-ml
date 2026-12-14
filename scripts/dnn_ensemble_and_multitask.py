"""
Two remaining analysis-suite items:

1. DNN-ensemble baseline: an ensemble of MLPs (bagged, different random seeds/
   bootstrap draws), matching Barnett/Yang et al. 2022's own reported top-
   performing architecture choice -- gives a number directly comparable to the
   literature's own reported values, rather than assuming comparability
   without actually running the analogous model.

2. Multi-task vs. single-task ablation: does a SINGLE MLP trained to predict
   all 6 gases jointly (sharing hidden representations) generalize to the
   external holdout better or worse than training 6 separate single-gas
   models? The 6 gases share underlying diffusion/solubility physics, so this
   is a real, non-obvious ablation question, not busywork.
"""
import sys
import json
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, 'scripts')
from benchmark_models import GASES, metrics, load_fing

N_ENSEMBLE = 10

def load_all():
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    _, X_trainA_full = load_fing('data/datasetA_fing_recomputed.csv')
    holdout_df = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    holdout_df = holdout_df[holdout_df['DuplicateStatus'] != 'fully_duplicate'].reset_index(drop=True)
    _, X_holdout_full_all = load_fing('data/holdout_fing.csv')
    keep_mask = (pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')['DuplicateStatus'] != 'fully_duplicate').values
    X_holdout_full = X_holdout_full_all[keep_mask]
    return trainA, X_trainA_full, holdout_df, X_holdout_full

def dnn_ensemble_single_gas():
    trainA, X_trainA_full, holdout_df, X_holdout_full = load_all()
    results = {}
    for gas in GASES:
        col = f'log10_{gas}'
        mask = trainA[col].notna()
        X_train = X_trainA_full[mask.values]
        y_train = trainA.loc[mask, col].values.astype(float)

        hmask = holdout_df[gas].notna()
        if hmask.sum() == 0:
            continue
        X_test = X_holdout_full[hmask.values]
        y_test = np.log10(holdout_df.loc[hmask, gas].values.astype(float))

        preds = []
        rng = np.random.RandomState(0)
        for i in range(N_ENSEMBLE):
            idx = rng.choice(len(y_train), size=len(y_train), replace=True)
            m = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=2000,
                              random_state=i, early_stopping=True)
            m.fit(X_train[idx], y_train[idx])
            preds.append(m.predict(X_test))
        preds = np.array(preds)
        y_pred_mean = preds.mean(axis=0)
        y_pred_std = preds.std(axis=0)
        met = metrics(y_test, y_pred_mean)
        results[gas] = {'metrics': met, 'ensemble_std_mean': float(y_pred_std.mean())}
        print(f'{gas} DNN-ensemble: R2={met["R2"]:.3f} MAE={met["MAE"]:.3f} '
              f'(ensemble std of predictions, mean={y_pred_std.mean():.3f})', flush=True)
    return results

def multitask_vs_singletask():
    trainA, X_trainA_full, holdout_df, X_holdout_full = load_all()
    # build the multi-task design: rows with AT LEAST one gas present, target matrix with NaN
    # for missing gases, trained jointly with a single shared-representation MLP per output
    # (sklearn's MLPRegressor supports multi-output natively when y is 2D and has no NaNs --
    # since different gases have different missingness, restrict multi-task training to rows
    # with ALL 6 gases present, a defined, smaller, but fully joint-trainable subset)
    gas_cols = [f'log10_{g}' for g in GASES]
    complete_mask = trainA[gas_cols].notna().all(axis=1)
    X_mt = X_trainA_full[complete_mask.values]
    Y_mt = trainA.loc[complete_mask, gas_cols].values.astype(float)
    print(f'Multi-task training subset (all 6 gases present): n={len(Y_mt)}', flush=True)

    mt_model = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=2000, random_state=0,
                             early_stopping=True)
    mt_model.fit(X_mt, Y_mt)

    results = {}
    for gi, gas in enumerate(GASES):
        hmask = holdout_df[gas].notna()
        if hmask.sum() == 0:
            continue
        X_test = X_holdout_full[hmask.values]
        y_test = np.log10(holdout_df.loc[hmask, gas].values.astype(float))
        y_pred_mt = mt_model.predict(X_test)[:, gi]
        met_mt = metrics(y_test, y_pred_mt)

        # single-task MLP on the SAME complete-case training subset, for a fair comparison
        st_model = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=2000, random_state=0,
                                 early_stopping=True)
        st_model.fit(X_mt, Y_mt[:, gi])
        y_pred_st = st_model.predict(X_test)
        met_st = metrics(y_test, y_pred_st)

        results[gas] = {
            'multitask_R2': met_mt['R2'], 'multitask_MAE': met_mt['MAE'],
            'singletask_R2': met_st['R2'], 'singletask_MAE': met_st['MAE'],
            'n_train_complete_case': len(Y_mt),
        }
        print(f'{gas}: multi-task R2={met_mt["R2"]:.3f} vs single-task (same subset) R2={met_st["R2"]:.3f}',
              flush=True)
    return results

def main():
    dnn_results = dnn_ensemble_single_gas()
    with open('data/dnn_ensemble_results.json', 'w') as f:
        json.dump(dnn_results, f, indent=2)
    print('wrote data/dnn_ensemble_results.json')

    mt_results = multitask_vs_singletask()
    with open('data/multitask_vs_singletask.json', 'w') as f:
        json.dump(mt_results, f, indent=2)
    print('wrote data/multitask_vs_singletask.json')

if __name__ == '__main__':
    main()
