"""
Gas-selectivity / Robeson-framing analysis. For each of four practically
relevant gas pairs (CO2/CH4, CO2/N2, O2/N2, H2/CO2), using each gas's own
already-identified best model (Table 2, trained on the complete Dataset A),
predict both gases for every holdout row where both were measured, and
compare predicted vs. measured ideal selectivity alpha_A/B = P_A/P_B. This
tests whether the models' predictions, used as a two-gas selectivity
screen (the real downstream use case this literature cares about), would
correctly rank candidate polymers -- not just whether each gas's single-gas
permeability prediction looks reasonable in isolation.

No literature Robeson-upper-bound curve parameters are used here: overlaying
the exact published boundary requires verified numeric parameters from the
primary source (Robeson, J. Membr. Sci. 320, 390-400, 2008), not assumed
from memory, consistent with this project's zero-fabrication discipline.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import sys
sys.path.insert(0, 'scripts')
from benchmark_models import MODELS, GASES, metrics, load_fing

BEST_MODEL_PER_GAS = {
    'He': 'PLS', 'H2': 'PLS', 'O2': 'Ridge',
    'N2': 'GradientBoosting', 'CO2': 'GradientBoosting', 'CH4': 'MLP',
}
PAIRS = [('CO2', 'CH4'), ('CO2', 'N2'), ('O2', 'N2'), ('H2', 'CO2')]


def main():
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    _, X_trainA = load_fing('data/datasetA_fing_recomputed.csv')
    dup = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    _, X_holdout_all = load_fing('data/holdout_fing.csv')
    keep183 = (dup['DuplicateStatus'] != 'fully_duplicate').values
    holdout = dup[keep183].reset_index(drop=True)
    X_holdout = X_holdout_all[keep183]

    fitted = {}
    pred_full = {}
    for gas in set([g for pair in PAIRS for g in pair]):
        col = f'log10_{gas}'
        tmask = trainA[col].notna()
        X_tr = X_trainA[tmask.values]
        y_tr = trainA.loc[tmask, col].values.astype(float)
        m = MODELS[BEST_MODEL_PER_GAS[gas]]()
        m.fit(X_tr, y_tr)
        fitted[gas] = m
        pred_full[gas] = np.asarray(m.predict(X_holdout)).ravel()

    results = {}
    for a, b in PAIRS:
        mask = holdout[a].notna() & holdout[b].notna()
        n = int(mask.sum())
        meas_a = holdout.loc[mask, a].values.astype(float)
        meas_b = holdout.loc[mask, b].values.astype(float)
        pred_log_a = pred_full[a][mask.values]
        pred_log_b = pred_full[b][mask.values]

        meas_sel = meas_a / meas_b
        pred_sel = 10 ** (pred_log_a - pred_log_b)
        log_meas_sel = np.log10(meas_sel)
        log_pred_sel = np.log10(pred_sel)

        r2_log_sel = metrics(log_meas_sel, log_pred_sel)['R2']
        mae_log_sel = metrics(log_meas_sel, log_pred_sel)['MAE']
        rho, pval = spearmanr(meas_sel, pred_sel)

        # top-decile screening check: of the real top-10% most selective
        # polymers (by measured selectivity), how many does the model's
        # predicted selectivity also rank in its own predicted top-10%?
        k = max(1, int(np.ceil(0.10 * n)))
        true_top = set(np.argsort(-meas_sel)[:k])
        pred_top = set(np.argsort(-pred_sel)[:k])
        overlap = len(true_top & pred_top)
        hit_rate = overlap / k

        key = f'{a}_{b}'
        results[key] = {
            'n': n,
            'model_A': BEST_MODEL_PER_GAS[a], 'model_B': BEST_MODEL_PER_GAS[b],
            'R2_log_selectivity': r2_log_sel,
            'MAE_log_selectivity': mae_log_sel,
            'spearman_rho': float(rho),
            'spearman_p': float(pval),
            'top_decile_k': k,
            'top_decile_hit_rate': hit_rate,
        }
        print(f'{a}/{b} (n={n}): R2(log-selectivity)={r2_log_sel:.3f} MAE={mae_log_sel:.3f} '
              f'Spearman rho={rho:.3f} (p={pval:.2e}) | top-decile hit rate={hit_rate:.2f} ({overlap}/{k})',
              flush=True)

    with open('data/robeson_selectivity_analysis.json', 'w') as f:
        json.dump(results, f, indent=2)
    print('wrote data/robeson_selectivity_analysis.json')


if __name__ == '__main__':
    main()
