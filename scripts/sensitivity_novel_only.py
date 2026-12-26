"""
Major Comment 1 / 8 sensitivity check (V1 round): rerun the main fingerprint
benchmark restricted to the 152 purely Novel holdout entries only (excluding
both the 11 fully_duplicate AND the 31 partial_duplicate blend/copolymer
entries), and compare against the main 183-row result, to test whether the
partial-duplicate blends materially affect the central finding.
"""
import json
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge
from sklearn.cross_decomposition import PLSRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.neural_network import MLPRegressor
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

GASES = ['He', 'H2', 'O2', 'N2', 'CO2', 'CH4']

MODELS = {
    'OLS': lambda: LinearRegression(),
    'Ridge': lambda: Ridge(alpha=1.0, random_state=0),
    'Lasso': lambda: Lasso(alpha=0.001, random_state=0, max_iter=5000),
    'ElasticNet': lambda: ElasticNet(alpha=0.001, l1_ratio=0.5, random_state=0, max_iter=5000),
    'BayesianRidge': lambda: BayesianRidge(),
    'PLS': lambda: PLSRegression(n_components=10),
    'KernelRidge': lambda: KernelRidge(alpha=1.0, kernel='rbf', gamma=0.01),
    'SVR': lambda: SVR(kernel='rbf', C=10, gamma='scale'),
    'kNN': lambda: KNeighborsRegressor(n_neighbors=5),
    'DecisionTree': lambda: DecisionTreeRegressor(random_state=0, max_depth=12),
    'RandomForest': lambda: RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1),
    'ExtraTrees': lambda: ExtraTreesRegressor(n_estimators=300, random_state=0, n_jobs=-1),
    'GradientBoosting': lambda: GradientBoostingRegressor(random_state=0),
    'XGBoost': lambda: xgb.XGBRegressor(n_estimators=300, random_state=0, n_jobs=-1, verbosity=0),
    'LightGBM': lambda: lgb.LGBMRegressor(n_estimators=300, random_state=0, n_jobs=-1, verbosity=-1),
    'CatBoost': lambda: cb.CatBoostRegressor(n_estimators=300, random_state=0, verbose=False),
    'GaussianProcess': lambda: GaussianProcessRegressor(
        kernel=ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
        random_state=0, normalize_y=True, n_restarts_optimizer=2),
    'MLP': lambda: MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=2000, random_state=0,
                                 early_stopping=True),
}


def r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_pred - y_true) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float('nan')


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float))))


def load_fing(path, name_col='Name'):
    df = pd.read_csv(path)
    X = df.drop(columns=['Name', 'n_components'], errors='ignore').values.astype(float)
    return X


def main():
    t0 = time.time()
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    X_trainA_full = load_fing('data/datasetA_fing_recomputed.csv')

    dup_df = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    orig_holdout = pd.read_csv('data/holdout_literature_extracted.csv')
    orig_holdout = orig_holdout[~orig_holdout['Name'].str.contains('Cytop', na=False)].reset_index(drop=True)
    X_holdout_full_all = load_fing('data/holdout_fing.csv')

    # 183-row benchmark: exclude only fully_duplicate (what the main paper already does)
    keep_183 = (dup_df['DuplicateStatus'] != 'fully_duplicate').values
    # 152-row sensitivity set: exclude fully_duplicate AND partial_duplicate (novel only)
    keep_152 = (dup_df['DuplicateStatus'] == 'novel').values

    holdout_183 = dup_df[keep_183].reset_index(drop=True)
    holdout_152 = dup_df[keep_152].reset_index(drop=True)
    X_183 = X_holdout_full_all[keep_183]
    X_152 = X_holdout_full_all[keep_152]

    results = {}
    for gas in GASES:
        col = f'log10_{gas}'
        tmask = trainA[col].notna()
        X_train = X_trainA_full[tmask.values]
        y_train = trainA.loc[tmask, col].values.astype(float)

        h183 = holdout_183[gas].notna()
        h152 = holdout_152[gas].notna()
        if h183.sum() == 0:
            continue
        Xt183 = X_183[h183.values]
        yt183 = np.log10(holdout_183.loc[h183, gas].values.astype(float))
        Xt152 = X_152[h152.values] if h152.sum() > 0 else None
        yt152 = np.log10(holdout_152.loc[h152, gas].values.astype(float)) if h152.sum() > 0 else None

        gas_out = {}
        for model_name, builder in MODELS.items():
            try:
                model = builder()
                model.fit(X_train, y_train)
                pred183 = np.asarray(model.predict(Xt183)).ravel()
                entry = {'n183': int(h183.sum()), 'R2_183': r2(yt183, pred183), 'MAE_183': mae(yt183, pred183)}
                if Xt152 is not None and len(yt152) > 1:
                    pred152 = np.asarray(model.predict(Xt152)).ravel()
                    entry.update({'n152': int(h152.sum()), 'R2_152': r2(yt152, pred152), 'MAE_152': mae(yt152, pred152)})
                else:
                    entry.update({'n152': int(h152.sum()) if Xt152 is not None else 0, 'R2_152': float('nan'), 'MAE_152': float('nan')})
                gas_out[model_name] = entry
            except Exception as e:
                gas_out[model_name] = {'error': str(e)}
        results[gas] = gas_out
        best_183 = max((v for v in gas_out.values() if 'R2_183' in v), key=lambda v: v['R2_183'])
        best_152 = max((v for v in gas_out.values() if 'R2_152' in v and not np.isnan(v['R2_152'])), key=lambda v: v['R2_152'], default=None)
        print(gas, 'best-183 R2=%.3f' % best_183['R2_183'],
              'best-152 R2=%.3f' % best_152['R2_152'] if best_152 else 'n/a')

    with open('data/sensitivity_novel_only.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Done in {time.time()-t0:.1f}s. Wrote data/sensitivity_novel_only.json')


if __name__ == '__main__':
    main()
