"""
Subgroup/slice analysis and error/failure-mode analysis: for the best-performing
model per gas (by external-holdout R2, from the already-run deduped benchmark),
refit once on the full Dataset-A training set and save per-row holdout
predictions/residuals, tagged by a polymer-family heuristic and by permeability
regime, so results can be stratified without needing to retrain anything else.
"""
import sys
import json
import numpy as np
import pandas as pd
import re

sys.path.insert(0, 'scripts')
from benchmark_models import MODELS, GASES, metrics, load_fing

FAMILY_PATTERNS = [
    # Troger's-base-containing names (including blends/crosslinked networks built from a
    # PIM-BM or PIM-1 component, e.g. "PIM-BM/TB", "XPIM-BM/TB-...") are tagged as the TB
    # family FIRST -- the TB chemistry (and, for the X-prefixed entries, the resulting
    # crosslinked network with no real Dataset-A analog) is the scientifically relevant,
    # overriding classification, not the PIM-BM/PIM-1 substring that also happens to match.
    # Checked before the generic PIM/ladder pattern below for exactly this reason.
    ("Troger's base ladder (incl. TB-containing blends/crosslinked networks)",
     re.compile(r"TB\b|Troger|TTA", re.I)),
    ('CANAL ladder', re.compile(r'CANAL', re.I)),
    # Commercial/commodity checked before the generic non-PIM polyimide bucket below, so
    # plain "PBI (Celazole)" and the carbonized/PPA-doped PBI derivatives are tagged here
    # (matching their real identity as a well-known commercial polymer), not swept into
    # "Polyimide (6FDA/other)" by the bare "PBI" substring that pattern would otherwise catch.
    ('Commercial/commodity (incl. PBI-derived)', re.compile(r'LDPE|HDPE|UHMWPE|PEI\b|PES\b|PBI|Cytop', re.I)),
    ('PIM/ladder (dioxin-dicyanobenzene)', re.compile(r'PIM-1|PIM-2|PIM-DBMP|PIM-BM|PIM-SBF|PIM-BTrip|PIM-Trip|PIM-SBI|PIM-1-IL|TZPIM|PIM-NH2|PIM-t-BOC|PIM-deBOC', re.I)),
    ('Polyimide (6FDA/other, non-PIM)', re.compile(r'6FD|PI-Im|PI-Blend|ionene', re.I)),
    ('Other/one-off', re.compile(r'.*')),
]

def tag_family(name):
    for label, patt in FAMILY_PATTERNS:
        if patt.search(name):
            return label
    return 'Other/one-off'

def main():
    best_models = json.load(open('data/benchmark_results_fing_deduped.json'))

    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    _, X_trainA_full = load_fing('data/datasetA_fing_recomputed.csv')

    holdout_df = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    holdout_df = holdout_df[holdout_df['DuplicateStatus'] != 'fully_duplicate'].reset_index(drop=True)
    _, X_holdout_full_all = load_fing('data/holdout_fing.csv')
    keep_mask = (pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')['DuplicateStatus'] != 'fully_duplicate').values
    X_holdout_full = X_holdout_full_all[keep_mask]

    all_rows = []
    worst_cases = {}
    for gas in GASES:
        if gas not in best_models:
            continue
        model_scores = [(m, r['external_holdout']['R2']) for m, r in best_models[gas].items() if 'error' not in r]
        model_scores.sort(key=lambda x: -x[1])
        best_name = model_scores[0][0]

        col = f'log10_{gas}'
        mask = trainA[col].notna()
        X_train = X_trainA_full[mask.values]
        y_train = trainA.loc[mask, col].values.astype(float)

        hmask = holdout_df[gas].notna()
        X_test = X_holdout_full[hmask.values]
        y_test_barrer = holdout_df.loc[hmask, gas].values.astype(float)
        y_test = np.log10(y_test_barrer)
        names_test = holdout_df.loc[hmask, 'Name'].values
        dupstatus_test = holdout_df.loc[hmask, 'DuplicateStatus'].values

        model = MODELS[best_name]()
        model.fit(X_train, y_train)
        y_pred = np.asarray(model.predict(X_test)).ravel()
        resid = y_pred - y_test

        for i in range(len(y_test)):
            all_rows.append({
                'gas': gas,
                'best_model': best_name,
                'Name': names_test[i],
                'family': tag_family(names_test[i]),
                'DuplicateStatus': dupstatus_test[i],
                'y_true_log10': float(y_test[i]),
                'y_pred_log10': float(y_pred[i]),
                'residual': float(resid[i]),
                'abs_residual': float(abs(resid[i])),
                'permeability_regime': 'ultra-high' if y_test[i] > np.percentile(y_test, 90) else
                                        ('low' if y_test[i] < np.percentile(y_test, 10) else 'mid'),
            })

        order = np.argsort(-np.abs(resid))[:3]
        worst_cases[gas] = [{'Name': names_test[i], 'abs_residual': float(abs(resid[i])),
                              'y_true_log10': float(y_test[i]), 'y_pred_log10': float(y_pred[i])}
                             for i in order]

    df = pd.DataFrame(all_rows)
    df.to_csv('data/subgroup_error_analysis.csv', index=False)
    print('wrote data/subgroup_error_analysis.csv', len(df), 'rows')

    print('\n=== Per-gas, per-family MAE (best model) ===')
    for gas in df['gas'].unique():
        sub = df[df['gas'] == gas]
        print(f'-- {gas} ({sub["best_model"].iloc[0]}) --')
        for fam, g in sub.groupby('family'):
            print(f'   {fam:40s} n={len(g):3d} MAE={g["abs_residual"].mean():.3f}')

    print('\n=== Per-gas, per-permeability-regime MAE (best model) ===')
    for gas in df['gas'].unique():
        sub = df[df['gas'] == gas]
        for regime, g in sub.groupby('permeability_regime'):
            print(f'   {gas} {regime:10s} n={len(g):3d} MAE={g["abs_residual"].mean():.3f}')

    with open('data/worst_case_rows.json', 'w') as f:
        json.dump(worst_cases, f, indent=2)
    print('\nwrote data/worst_case_rows.json')

if __name__ == '__main__':
    main()
