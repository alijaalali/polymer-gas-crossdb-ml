"""
Major Comment 6 (V1 round): gas permeability depends on more than repeat-unit
structure (aging, thermal/solvent treatment, crosslinking, molecular weight,
feed conditions). Report separate benchmarks for (1) neat, structurally-defined
polymers, (2) blends/copolymers, and (3) crosslinked/thermally-modified/
carbonized materials, using each gas's already-identified best model (no
retraining -- same trained-on-full-Dataset-A models as the main benchmark,
evaluated on each holdout subset).
"""
import json
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, 'scripts')
from benchmark_models import MODELS, GASES, metrics, load_fing

BEST_MODEL_PER_GAS = {
    'He': 'PLS', 'H2': 'PLS', 'O2': 'Ridge',
    'N2': 'MLP', 'CO2': 'GradientBoosting', 'CH4': 'MLP',
}


def classify(name, smiles):
    s = str(smiles)
    is_blend = ('COPOLYMER' in s or 'BLEND' in s or 'GRAFT' in s or
                'PRECURSOR' in s or '|' in s)
    n = str(name).lower()
    is_modified = any(k in n for k in [
        'crosslink', 'carboniz', 'xpim', 'cms@', '@900', '@800', '@700', '@600',
    ])
    if is_blend and is_modified:
        return 'blend_and_modified'
    if is_blend:
        return 'blend_copolymer'
    if is_modified:
        return 'crosslinked_modified_carbonized'
    return 'neat'


def main():
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    X_trainA_full = load_fing('data/datasetA_fing_recomputed.csv')[1] if False else None
    _, X_trainA_full = load_fing('data/datasetA_fing_recomputed.csv')

    dup = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    _, X_holdout_all = load_fing('data/holdout_fing.csv')
    assert len(dup) == X_holdout_all.shape[0], (len(dup), X_holdout_all.shape[0])

    keep183 = (dup['DuplicateStatus'] != 'fully_duplicate').values
    holdout = dup[keep183].reset_index(drop=True)
    X_holdout = X_holdout_all[keep183]

    holdout['PolymerType'] = [
        classify(n, s) for n, s in zip(holdout['Name'], holdout['Smiles'])
    ]
    print(holdout['PolymerType'].value_counts())

    results = {}
    for gas in GASES:
        col = f'log10_{gas}'
        tmask = trainA[col].notna()
        X_train = X_trainA_full[tmask.values]
        y_train = trainA.loc[tmask, col].values.astype(float)
        model = MODELS[BEST_MODEL_PER_GAS[gas]]()
        model.fit(X_train, y_train)

        gas_out = {}
        hmask_all = holdout[gas].notna()
        for cat in ['neat', 'blend_copolymer', 'crosslinked_modified_carbonized', 'blend_and_modified']:
            cmask = (holdout['PolymerType'] == cat) & hmask_all
            n = int(cmask.sum())
            if n < 3:
                gas_out[cat] = {'n': n, 'R2': None, 'MAE': None, 'note': 'too few rows'}
                continue
            Xc = X_holdout[cmask.values]
            yc = np.log10(holdout.loc[cmask, gas].values.astype(float))
            pred = np.asarray(model.predict(Xc)).ravel()
            m = metrics(yc, pred)
            gas_out[cat] = {'n': n, 'R2': m['R2'], 'MAE': m['MAE']}
        results[gas] = {'model': BEST_MODEL_PER_GAS[gas], 'by_type': gas_out}
        print(gas, BEST_MODEL_PER_GAS[gas],
              {k: (v['R2'], v['n']) for k, v in gas_out.items()})

    with open('data/subgroup_by_polymer_type.json', 'w') as f:
        json.dump(results, f, indent=2)
    print('wrote data/subgroup_by_polymer_type.json')


if __name__ == '__main__':
    main()
