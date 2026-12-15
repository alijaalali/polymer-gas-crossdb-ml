"""
Hyperparameter sensitivity sweep: for RandomForest and GradientBoosting (the
two tree-ensemble families that performed reasonably across gases), sweep a
small, defensible grid and check how much external-holdout R2 actually moves
-- consistent with a general materials-informatics finding that model-FAMILY choice matters far
more than hyperparameter tuning within a family, for two representative
gases (CO2, the cleanest generalization-gap result, and N2).
"""
import sys
import json
import itertools
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

sys.path.insert(0, 'scripts')
from benchmark_models import metrics, load_fing

RF_GRID = {'n_estimators': [100, 300, 600], 'max_depth': [None, 10, 20]}
GBM_GRID = {'n_estimators': [100, 300, 600], 'learning_rate': [0.01, 0.1, 0.2]}

def main():
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    _, X_trainA_full = load_fing('data/datasetA_fing_recomputed.csv')

    holdout_df = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    holdout_df = holdout_df[holdout_df['DuplicateStatus'] != 'fully_duplicate'].reset_index(drop=True)
    _, X_holdout_full_all = load_fing('data/holdout_fing.csv')
    keep_mask = (pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')['DuplicateStatus'] != 'fully_duplicate').values
    X_holdout_full = X_holdout_full_all[keep_mask]

    results = {}
    for gas in ['CO2', 'N2']:
        col = f'log10_{gas}'
        mask = trainA[col].notna()
        X_train = X_trainA_full[mask.values]
        y_train = trainA.loc[mask, col].values.astype(float)
        hmask = holdout_df[gas].notna()
        X_test = X_holdout_full[hmask.values]
        y_test = np.log10(holdout_df.loc[hmask, gas].values.astype(float))

        gas_out = {'RandomForest': [], 'GradientBoosting': []}
        for ne, md in itertools.product(RF_GRID['n_estimators'], RF_GRID['max_depth']):
            m = RandomForestRegressor(n_estimators=ne, max_depth=md, random_state=0, n_jobs=-1)
            m.fit(X_train, y_train)
            r2 = metrics(y_test, m.predict(X_test))['R2']
            gas_out['RandomForest'].append({'n_estimators': ne, 'max_depth': md, 'R2': r2})
            print(f'{gas} RF n_estimators={ne} max_depth={md}: R2={r2:.3f}', flush=True)

        for ne, lr in itertools.product(GBM_GRID['n_estimators'], GBM_GRID['learning_rate']):
            m = GradientBoostingRegressor(n_estimators=ne, learning_rate=lr, random_state=0)
            m.fit(X_train, y_train)
            r2 = metrics(y_test, m.predict(X_test))['R2']
            gas_out['GradientBoosting'].append({'n_estimators': ne, 'learning_rate': lr, 'R2': r2})
            print(f'{gas} GBM n_estimators={ne} learning_rate={lr}: R2={r2:.3f}', flush=True)

        for family in gas_out:
            r2s = [r['R2'] for r in gas_out[family]]
            print(f'{gas} {family}: R2 range [{min(r2s):.3f}, {max(r2s):.3f}], spread={max(r2s)-min(r2s):.3f}')
        results[gas] = gas_out

    with open('data/hyperparam_sensitivity.json', 'w') as f:
        json.dump(results, f, indent=2)
    print('wrote data/hyperparam_sensitivity.json')

if __name__ == '__main__':
    main()
