"""
Quantitative analysis of real, literature-compiled experimental diffusivity
(D) and solubility (S) data (polyVERSE's own gas-transport collection,
d_exp_*/s_exp_* columns) to test whether topological polar surface area
(TPSA), the dominant SHAP feature for whole-permeability predictions
(Section 3.5), acts mainly through the solubility term or the diffusivity
term of the solution-diffusion relationship P = D * S. No new permeability
model is involved here: this is a direct, descriptive correlation analysis
of real compiled D and S measurements against a computed structural
descriptor, not a prediction task.
"""
import re
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog('rdApp.*')

GASES = ['He', 'H2', 'O2', 'N2', 'CO2', 'CH4']


def canon_and_tpsa(smi):
    if not isinstance(smi, str):
        return None, None
    s = re.sub(r'\[[a-z]\]', '*', smi)
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None, None
    return Chem.MolToSmiles(m), Descriptors.TPSA(m)


def main():
    df = pd.read_csv('data/polyverse_master_transport.csv')

    results = {}
    for gas in GASES:
        dexp = df[df['property'] == f'd_exp_{gas}'].copy()
        sexp = df[df['property'] == f's_exp_{gas}'].copy()
        if len(dexp) < 10 or len(sexp) < 10:
            continue

        dexp[['canon', 'TPSA']] = dexp['p_csmiles'].apply(
            lambda s: pd.Series(canon_and_tpsa(s)))
        sexp[['canon', 'TPSA']] = sexp['p_csmiles'].apply(
            lambda s: pd.Series(canon_and_tpsa(s)))
        dexp = dexp.dropna(subset=['canon', 'TPSA', 'value'])
        sexp = sexp.dropna(subset=['canon', 'TPSA', 'value'])
        if len(dexp) < 10 or len(sexp) < 10:
            continue

        rho_d, p_d = spearmanr(dexp['TPSA'], dexp['value'])
        rho_s, p_s = spearmanr(sexp['TPSA'], sexp['value'])

        results[gas] = {
            'n_diffusivity': int(len(dexp)),
            'n_unique_diffusivity': int(dexp['canon'].nunique()),
            'spearman_TPSA_vs_logD': float(rho_d),
            'p_TPSA_vs_logD': float(p_d),
            'n_solubility': int(len(sexp)),
            'n_unique_solubility': int(sexp['canon'].nunique()),
            'spearman_TPSA_vs_logS': float(rho_s),
            'p_TPSA_vs_logS': float(p_s),
        }
        print(f'{gas}: TPSA vs log10(D) rho={rho_d:.3f} (p={p_d:.2e}, n={len(dexp)}) | '
              f'TPSA vs log10(S) rho={rho_s:.3f} (p={p_s:.2e}, n={len(sexp)})')

    with open('data/diffusivity_solubility_analysis.json', 'w') as f:
        json.dump(results, f, indent=2)
    print('wrote data/diffusivity_solubility_analysis.json')


if __name__ == '__main__':
    main()
