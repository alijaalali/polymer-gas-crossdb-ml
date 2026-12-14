"""
CANAL-free core benchmark: train 14+ ML models on Dataset A (Barnett/Yang et al.)
and evaluate on the real out-of-lineage literature holdout set.

Features: 2048-bit Morgan fingerprint (radius 2), the top-performing feature
choice in Yang et al. 2022's own benchmark.
Target: raw (non-imputed) log10(permeability), one model per gas.
"""
import csv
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
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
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

def metrics(y_true, y_pred, n_features=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    abs_err = np.abs(err)
    n = len(y_true)
    out = {}
    out['n'] = n
    out['MAE'] = float(np.mean(abs_err))
    out['MSE'] = float(np.mean(err**2))
    out['RMSE'] = float(np.sqrt(out['MSE']))
    out['MedAE'] = float(np.median(abs_err))
    out['MaxError'] = float(np.max(abs_err))
    out['MBE'] = float(np.mean(err))
    out['SSE'] = float(np.sum(err**2))
    out['SAE'] = float(np.sum(abs_err))
    ss_res = np.sum(err**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    out['R2'] = float(1 - ss_res/ss_tot) if ss_tot > 0 else float('nan')
    # Adjusted R2 requires the number of predictors (p), which varies by feature set
    # (2048 for Morgan fingerprints, 217 for RDKit descriptors) and model (PLS/PCA-type
    # models effectively use fewer latent dimensions) -- pass explicitly when known;
    # left NaN otherwise rather than silently assumed from an arbitrary placeholder.
    if n_features is not None and n > n_features + 1:
        out['AdjustedR2'] = float(1 - (1 - out['R2']) * (n - 1) / (n - n_features - 1))
    else:
        out['AdjustedR2'] = float('nan')
    out['ExplainedVariance'] = float(1 - np.var(err)/np.var(y_true)) if np.var(y_true) > 0 else float('nan')
    out['TSS'] = float(ss_tot)
    out['ESS'] = float(ss_tot - ss_res)
    # percentage/relative metrics -- only meaningful if y_true never crosses zero;
    # log10(permeability) values are negative/positive real numbers, so "percentage error"
    # metrics are computed on the (always-positive) BACK-TRANSFORMED permeability instead.
    y_true_lin = 10**y_true
    y_pred_lin = 10**y_pred
    rel_err = (y_pred_lin - y_true_lin) / y_true_lin
    out['MAPE'] = float(np.mean(np.abs(rel_err)) * 100)
    out['SMAPE'] = float(np.mean(2*np.abs(y_pred_lin-y_true_lin)/(np.abs(y_true_lin)+np.abs(y_pred_lin)+1e-12)) * 100)
    out['MPE'] = float(np.mean(rel_err) * 100)
    naive_mae = np.mean(np.abs(np.diff(y_true))) if n > 1 else float('nan')
    out['MASE'] = float(out['MAE'] / naive_mae) if naive_mae and naive_mae > 0 else float('nan')
    out['RMSLE'] = float(np.sqrt(np.mean((np.log1p(np.maximum(y_pred_lin,0)) - np.log1p(np.maximum(y_true_lin,0)))**2)))
    out['MSLE'] = out['RMSLE']**2
    delta = 1.0
    huber = np.where(abs_err <= delta, 0.5*err**2, delta*(abs_err - 0.5*delta))
    out['HuberLoss'] = float(np.mean(huber))
    out['LogCoshLoss'] = float(np.mean(np.log(np.cosh(err))))
    tau = 0.5
    pinball = np.maximum(tau*err, (tau-1)*err)
    out['PinballLoss'] = float(np.mean(pinball))
    rmse_naive = np.sqrt(np.mean(np.diff(y_true)**2)) if n > 1 else float('nan')
    out['RMSSE'] = float(out['RMSE'] / rmse_naive) if rmse_naive and rmse_naive > 0 else float('nan')
    out['MAAPE'] = float(np.mean(np.arctan(np.abs(rel_err))) * 100)
    out['RSE'] = float(ss_res/ss_tot) if ss_tot > 0 else float('nan')
    out['RRSE'] = float(np.sqrt(out['RSE'])) if not np.isnan(out['RSE']) else float('nan')
    out['RAE'] = float(np.sum(abs_err)/np.sum(np.abs(y_true-np.mean(y_true)))) if np.sum(np.abs(y_true-np.mean(y_true))) > 0 else float('nan')
    out['NRMSE'] = float(out['RMSE']/(np.max(y_true)-np.min(y_true))) if (np.max(y_true)-np.min(y_true)) > 0 else float('nan')
    out['NMAE'] = float(out['MAE']/(np.max(y_true)-np.min(y_true))) if (np.max(y_true)-np.min(y_true)) > 0 else float('nan')
    out['CV_RMSE'] = float(out['RMSE']/np.mean(y_true)) if np.mean(y_true) != 0 else float('nan')
    out['WMAPE'] = float(np.sum(abs_err)/np.sum(np.abs(y_true))) * 100 if np.sum(np.abs(y_true)) > 0 else float('nan')
    return out

def load_fing(path, name_col='Name'):
    df = pd.read_csv(path)
    names = df[name_col].values
    X = df.drop(columns=['Name', 'n_components'], errors='ignore').values.astype(float)
    return names, X

def main():
    t0 = time.time()
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    _, X_trainA_full = load_fing('data/datasetA_fing_recomputed.csv')

    holdout_df = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    # exclude rows that are pure re-measurements of a compound already in Dataset A (real leakage,
    # not a test of generalization to new chemistry) -- keep partial_duplicate (novel blends/networks
    # built from one known component) and novel rows only. See scripts/check_leakage.py.
    holdout_df = holdout_df[holdout_df['DuplicateStatus'] != 'fully_duplicate'].reset_index(drop=True)
    holdout_names_full, X_holdout_full_all = load_fing('data/holdout_fing.csv')
    # holdout_fing.csv was computed from the ORIGINAL (pre-dedup) holdout_literature_extracted.csv,
    # so re-align by Name + row position before filtering fully_duplicate rows out.
    orig_holdout = pd.read_csv('data/holdout_literature_extracted.csv')
    orig_holdout = orig_holdout[~orig_holdout['Name'].str.contains('Cytop', na=False)].reset_index(drop=True)
    keep_mask = (pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')['DuplicateStatus'] != 'fully_duplicate').values
    X_holdout_full = X_holdout_full_all[keep_mask]
    assert X_holdout_full.shape[0] == len(holdout_df), (X_holdout_full.shape, len(holdout_df))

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
        y_test_barrer = holdout_df.loc[hmask, gas].values.astype(float)
        y_test = np.log10(y_test_barrer)

        gas_results = {}
        for model_name, builder in MODELS.items():
            try:
                model = builder()
                model.fit(X_train, y_train)
                y_pred_train_cv = None
                kf = KFold(n_splits=5, shuffle=True, random_state=0)
                cv_preds = np.zeros_like(y_train)
                fold_metrics_list = []
                for tr_idx, va_idx in kf.split(X_train):
                    m2 = builder()
                    m2.fit(X_train[tr_idx], y_train[tr_idx])
                    pred = np.asarray(m2.predict(X_train[va_idx])).ravel()
                    cv_preds[va_idx] = pred
                    fold_metrics_list.append(metrics(y_train[va_idx], pred))
                # Pooled: one set of metrics computed on all out-of-fold predictions
                # concatenated together. Mean-of-folds: each fold's own metrics computed
                # separately, then averaged. These can diverge noticeably for a
                # heavy-tailed target (as ours is, spanning 6+ orders of magnitude) --
                # pooled R2 is more sensitive to the handful of folds that happen to draw
                # the widest-range points, per Jafari/Salehi/Castro Dominguez, J. Membr.
                # Sci. 760, 126184 (2026), who report both for exactly this reason. Report
                # both rather than picking one, per that same paper's own argument that
                # mean-of-folds is the more conservative, fold-comparable number.
                cv_metrics = metrics(y_train, cv_preds)
                mean_of_folds = {
                    k: float(np.mean([fm[k] for fm in fold_metrics_list if not np.isnan(fm[k])]))
                    if any(not np.isnan(fm[k]) for fm in fold_metrics_list) else float('nan')
                    for k in cv_metrics
                }

                y_pred_test = np.asarray(model.predict(X_test)).ravel()
                test_metrics = metrics(y_test, y_pred_test)

                gas_results[model_name] = {
                    'cv_5fold_within_datasetA': cv_metrics,
                    'cv_5fold_mean_of_folds': mean_of_folds,
                    'external_holdout': test_metrics,
                }
                print(f'{gas} / {model_name}: n_train={mask.sum()}, n_test={hmask.sum()}, '
                      f'CV R2 pooled={cv_metrics["R2"]:.3f} mean-of-folds={mean_of_folds["R2"]:.3f} '
                      f'MAE={cv_metrics["MAE"]:.3f} | '
                      f'Holdout R2={test_metrics["R2"]:.3f} MAE={test_metrics["MAE"]:.3f}')
            except Exception as e:
                gas_results[model_name] = {'error': str(e)}
                print(f'{gas} / {model_name}: FAILED: {e}')
        results[gas] = gas_results

    with open('data/benchmark_results_fing_deduped.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Done in {time.time()-t0:.1f}s. Wrote data/benchmark_results_fing_deduped.json')

if __name__ == '__main__':
    main()
