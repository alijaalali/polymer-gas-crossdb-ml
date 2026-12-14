"""
SHAP feature attribution: for each gas's best RDKit-descriptor-based model
(interpretable features, unlike opaque fingerprint bits), compute SHAP values
on the external holdout set to identify which descriptors drive predictions
and failures.
"""
import sys
import json
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
import shap

sys.path.insert(0, 'scripts')
from benchmark_models import GASES, load_fing

def main():
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    desc_names, X_trainA_full = load_fing('data/datasetA_desc_recomputed.csv')
    desc_df = pd.read_csv('data/datasetA_desc_recomputed.csv')
    feature_names = [c for c in desc_df.columns if c != 'Name']

    holdout_df = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    holdout_df = holdout_df[holdout_df['DuplicateStatus'] != 'fully_duplicate'].reset_index(drop=True)
    _, X_holdout_full_all = load_fing('data/holdout_desc.csv')
    keep_mask = (pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')['DuplicateStatus'] != 'fully_duplicate').values
    X_holdout_full = X_holdout_full_all[keep_mask]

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

        imputer = SimpleImputer(strategy='median')
        scaler = StandardScaler()
        X_train = scaler.fit_transform(imputer.fit_transform(X_train_raw))
        X_test = scaler.transform(imputer.transform(X_test_raw))

        model = GradientBoostingRegressor(random_state=0)
        model.fit(X_train, y_train)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)

        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        top_idx = np.argsort(-mean_abs_shap)[:15]
        top_features = [(feature_names[i], float(mean_abs_shap[i])) for i in top_idx]

        results[gas] = {'top_features_by_mean_abs_shap': top_features}
        print(f'{gas}: top 5 descriptors by mean |SHAP|:')
        for name, val in top_features[:5]:
            print(f'   {name:30s} {val:.4f}')

        np.save(f'data/shap_values_{gas}.npy', shap_values)

    with open('data/shap_top_features.json', 'w') as f:
        json.dump(results, f, indent=2)
    print('wrote data/shap_top_features.json and per-gas shap_values_<gas>.npy arrays')

if __name__ == '__main__':
    main()
