"""
Two analysis-suite items that share infrastructure, run together:

1. Robustness/adversarial stress-testing: inject synthetic Gaussian label noise
   into the training targets, calibrated to realistic measurement uncertainty
   (same design as paper 28's synthetic-noise-vs-real-shift comparison), and
   check how much that degrades external-holdout performance relative to the
   REAL cross-database shift already measured -- if synthetic noise degrades
   performance far less than the real shift does, that rules out "it's just
   label noise" and implicates genuine covariate/domain shift instead.

2. Calibration curves: for the one native-uncertainty model (GaussianProcess)
   and a bootstrap-ensemble uncertainty estimate (RandomForest's per-tree
   spread), check predicted-vs-empirical coverage on the external holdout --
   the paper's own single most important UQ result, since generalization
   failure of this kind often comes with miscalibrated (overconfident)
   uncertainty too.
"""
import sys
import json
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, 'scripts')
from benchmark_models import GASES, metrics, load_fing, MODELS

NOISE_SDS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]  # in log10 units; real inter-lab reproducibility
                                              # for gas permeability is commonly cited around
                                              # 0.1-0.3 log10 units (a factor of ~1.3-2x)
N_REPEATS = 10

def main():
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    _, X_trainA_full = load_fing('data/datasetA_fing_recomputed.csv')

    holdout_df = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    holdout_df = holdout_df[holdout_df['DuplicateStatus'] != 'fully_duplicate'].reset_index(drop=True)
    _, X_holdout_full_all = load_fing('data/holdout_fing.csv')
    keep_mask = (pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')['DuplicateStatus'] != 'fully_duplicate').values
    X_holdout_full = X_holdout_full_all[keep_mask]

    robustness_results = {}
    calibration_results = {}
    rng = np.random.RandomState(0)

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

        # --- 1. Robustness to synthetic label noise ---
        noise_out = {}
        for sd in NOISE_SDS:
            r2s = []
            for rep in range(N_REPEATS if sd > 0 else 1):
                y_noisy = y_train + (rng.normal(0, sd, size=len(y_train)) if sd > 0 else 0)
                m = RandomForestRegressor(n_estimators=300, random_state=rep, n_jobs=-1)
                m.fit(X_train, y_noisy)
                pred = m.predict(X_test)
                r2s.append(metrics(y_test, pred)['R2'])
            noise_out[sd] = {'mean_R2': float(np.mean(r2s)), 'std_R2': float(np.std(r2s))}
        robustness_results[gas] = noise_out
        print(f'{gas} robustness done: R2 at noise_sd=0 -> {noise_out[0.0]["mean_R2"]:.3f}, '
              f'at noise_sd=0.3 -> {noise_out[0.3]["mean_R2"]:.3f}', flush=True)

        # --- 2. Calibration: GP native uncertainty + RF ensemble spread ---
        gp = GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
            random_state=0, normalize_y=True, n_restarts_optimizer=2)
        gp.fit(X_train, y_train)
        gp_mean, gp_std = gp.predict(X_test, return_std=True)

        rf = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
        rf.fit(X_train, y_train)
        tree_preds = np.array([tree.predict(X_test) for tree in rf.estimators_])
        rf_mean = tree_preds.mean(axis=0)
        rf_std = tree_preds.std(axis=0)

        def coverage_curve(mean, std, y_true):
            out = {}
            for z, nominal in [(0.674, 0.50), (1.0, 0.683), (1.645, 0.90), (1.96, 0.95)]:
                lo, hi = mean - z * std, mean + z * std
                empirical = float(np.mean((y_true >= lo) & (y_true <= hi)))
                out[nominal] = empirical
            return out

        calibration_results[gas] = {
            'GaussianProcess': coverage_curve(gp_mean, gp_std, y_test),
            'RandomForest_ensemble_spread': coverage_curve(rf_mean, rf_std, y_test),
        }
        print(f'{gas} calibration (nominal 95% -> empirical): '
              f'GP={calibration_results[gas]["GaussianProcess"][0.95]:.3f}, '
              f'RF={calibration_results[gas]["RandomForest_ensemble_spread"][0.95]:.3f}', flush=True)

    with open('data/robustness_noise.json', 'w') as f:
        json.dump(robustness_results, f, indent=2)
    with open('data/calibration_results.json', 'w') as f:
        json.dump(calibration_results, f, indent=2)
    print('wrote data/robustness_noise.json and data/calibration_results.json')

if __name__ == '__main__':
    main()
