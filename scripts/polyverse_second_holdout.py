"""
Second, independent external test set: experimental gas-permeability data
from the Ramprasad group's polyVERSE repository (Other/Gas_permeability_
solubility_diffusivity/master_transport_2025_08_13.csv), itself drawing in
part on the dataset of Phan et al. 2024 (npj Comput. Mater. 10, 186,
already cited in this manuscript). Screened for structural overlap against
Dataset A and our own 194-entry literature holdout at the canonical-SMILES
level (polyVERSE's own repeat-unit dummy-atom convention, e.g. [d]/[e]/[g],
normalized to RDKit's standard "*" before canonicalization). Rows whose
structure overlaps either are excluded; the remaining structures form a
second, fully independent out-of-lineage test, evaluated with each gas's
already-identified (Table 2) model, no retraining.
"""
import re
import json
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import AllChem
import sys
sys.path.insert(0, 'scripts')
from benchmark_models import MODELS, GASES, metrics, load_fing

RDLogger.DisableLog('rdApp.*')

BEST_MODEL_PER_GAS = {
    'He': 'PLS', 'H2': 'PLS', 'O2': 'Ridge',
    'N2': 'GradientBoosting', 'CO2': 'GradientBoosting', 'CH4': 'MLP',
}


def canon(smi):
    if not isinstance(smi, str):
        return None
    s = re.sub(r'\[[a-z]\]', '*', smi)
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None


def morgan_fp(smi, n_bits=2048):
    s = re.sub(r'\[[a-z]\]', '*', smi)
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    return np.array(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=n_bits))


def main():
    pv = pd.read_csv('data/polyverse_master_transport.csv')
    pexp = pv[pv['property'].str.startswith('p_exp_') & (pv['property'] != 'p_exp_H2O')].copy()
    pexp['gas'] = pexp['property'].str.replace('p_exp_', '', regex=False)
    pexp['canon'] = pexp['p_csmiles'].apply(canon)
    pexp = pexp.dropna(subset=['canon'])
    # value column is log10(permeability); unscaled_value is the raw permeability
    # coefficient in (cc*cm)/(cm^2*s*cmHg); 1 Barrer = 1e-10 of that unit.
    pexp['permeability_barrer'] = pexp['unscaled_value'] * 1e10
    pexp['log10_barrer'] = np.log10(pexp['permeability_barrer'])

    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    train_canon = set(c for c in (canon(s) for s in trainA['Smiles'].dropna().unique()) if c)

    holdout = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    holdout = holdout[holdout['DuplicateStatus'] != 'fully_duplicate']
    hsingle = holdout[~holdout['Smiles'].str.contains(r'\||COPOLYMER|BLEND|GRAFT|PRECURSOR', regex=True, na=False)]
    holdout_canon = set(c for c in (canon(s) for s in hsingle['Smiles'].dropna().unique()) if c)

    novel_mask = ~pexp['canon'].isin(train_canon) & ~pexp['canon'].isin(holdout_canon)
    novel = pexp[novel_mask].copy()
    print(f'Total experimental permeability rows: {len(pexp)}; unique structures: {pexp["canon"].nunique()}')
    print(f'Novel (not in Dataset A or our own holdout) rows: {len(novel)}; '
          f'unique novel structures: {novel["canon"].nunique()}')

    trainA_fp = {}
    _, X_trainA_fing = load_fing('data/datasetA_fing_recomputed.csv')
    for i, smi in enumerate(trainA['Smiles']):
        pass

    results = {}
    for gas in GASES:
        col = f'log10_{gas}'
        tmask = trainA[col].notna()
        X_train = X_trainA_fing[tmask.values]
        y_train = trainA.loc[tmask, col].values.astype(float)
        m = MODELS[BEST_MODEL_PER_GAS[gas]]()
        m.fit(X_train, y_train)

        g = novel[novel['gas'] == gas].copy()
        g = g.dropna(subset=['log10_barrer'])
        g = g[np.isfinite(g['log10_barrer'])]
        if len(g) < 3:
            results[gas] = {'n': len(g), 'note': 'too few rows'}
            print(gas, 'too few rows:', len(g))
            continue
        fps = g['canon'].apply(morgan_fp)
        valid = fps.notna()
        g = g[valid.values]
        X_g = np.vstack(fps[valid].values)
        y_g = g['log10_barrer'].values.astype(float)
        pred = np.asarray(m.predict(X_g)).ravel()
        met = metrics(y_g, pred)
        results[gas] = {
            'model': BEST_MODEL_PER_GAS[gas],
            'n': int(len(y_g)),
            'n_unique_structures': int(g['canon'].nunique()),
            'R2': met['R2'],
            'MAE': met['MAE'],
        }
        print(gas, BEST_MODEL_PER_GAS[gas], 'n=%d (unique=%d) R2=%.3f MAE=%.3f' %
              (len(y_g), g['canon'].nunique(), met['R2'], met['MAE']))

    with open('data/polyverse_second_holdout_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print('wrote data/polyverse_second_holdout_results.json')


if __name__ == '__main__':
    main()
