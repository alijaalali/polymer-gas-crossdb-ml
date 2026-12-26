"""
Task 2 (Ali, approved as a parallel comparison alongside the existing retrospective
analyses, not a restructure): redo the parity-plot/residual data, the leverage/
Williams-plot applicability-domain diagnostic, the material-type stratification,
both external-dataset evaluations (our own 183-row holdout and the polyVERSE
second holdout), and the Robeson/selectivity analysis using each gas's PROSPECTIVE
(Dataset-A-CV-selected) model instead of the retrospective (best-holdout-score)
model already used throughout Sections 3.1-3.19. The prospective model picks come
directly from data/validation_redesign.json's own dynamic CV-ranking selection
(never hardcoded here), matching Table 3's own prospective column exactly.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import re
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import AllChem
import sys
sys.path.insert(0, 'scripts')
from benchmark_models import MODELS, GASES, metrics, load_fing

RDLogger.DisableLog('rdApp.*')

with open('data/validation_redesign.json') as f:
    _vr = json.load(f)
PROSPECTIVE_MODEL_PER_GAS = {g: _vr['prospective_vs_retrospective'][g]['prospective_model'] for g in GASES}
print('Prospective model per gas (from validation_redesign.json):', PROSPECTIVE_MODEL_PER_GAS, flush=True)

PCA_COMPONENTS = 20


def load_desc(path):
    df = pd.read_csv(path)
    names = df['Name'].values
    X = df.drop(columns=['Name', 'n_components'], errors='ignore').values.astype(float)
    return names, X


def load_core():
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    _, X_trainA_fing = load_fing('data/datasetA_fing_recomputed.csv')
    _, X_trainA_desc = load_desc('data/datasetA_desc_recomputed.csv')

    dup = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    keep183 = (dup['DuplicateStatus'] != 'fully_duplicate').values
    holdout = dup[keep183].reset_index(drop=True)
    _, X_holdout_fing_all = load_fing('data/holdout_fing.csv')
    _, X_holdout_desc_all = load_desc('data/holdout_desc.csv')
    X_holdout_fing = X_holdout_fing_all[keep183]
    X_holdout_desc = X_holdout_desc_all[keep183]
    return trainA, X_trainA_fing, X_trainA_desc, holdout, X_holdout_fing, X_holdout_desc


def parity_and_williams(trainA, X_trainA_fing, X_trainA_desc, holdout, X_holdout_fing, X_holdout_desc):
    parity_out, williams_out = {}, {}
    for gas in GASES:
        col = f'log10_{gas}'
        tmask = trainA[col].notna()
        X_train_fing = X_trainA_fing[tmask.values]
        X_train_desc = X_trainA_desc[tmask.values]
        y_train = trainA.loc[tmask, col].values.astype(float)

        hmask = holdout[gas].notna()
        X_test_fing = X_holdout_fing[hmask.values]
        X_test_desc = X_holdout_desc[hmask.values]
        y_test = np.log10(holdout.loc[hmask, gas].values.astype(float))

        builder = MODELS[PROSPECTIVE_MODEL_PER_GAS[gas]]
        kf = KFold(n_splits=5, shuffle=True, random_state=0)
        cv_pred = np.zeros_like(y_train)
        for tr_idx, va_idx in kf.split(X_train_fing):
            m = builder()
            m.fit(X_train_fing[tr_idx], y_train[tr_idx])
            cv_pred[va_idx] = np.asarray(m.predict(X_train_fing[va_idx])).ravel()
        m_full = builder()
        m_full.fit(X_train_fing, y_train)
        test_pred = np.asarray(m_full.predict(X_test_fing)).ravel()
        train_resid = cv_pred - y_train
        test_resid = test_pred - y_test

        parity_out[gas] = {
            'model': PROSPECTIVE_MODEL_PER_GAS[gas],
            'train_true': y_train.tolist(), 'train_pred_cv': cv_pred.tolist(),
            'test_true': y_test.tolist(), 'test_pred': test_pred.tolist(),
            'train_residual_cv': train_resid.tolist(), 'test_residual': test_resid.tolist(),
        }

        D_train = np.where(np.isfinite(X_train_desc), X_train_desc, np.nan)
        D_test = np.where(np.isfinite(X_test_desc), X_test_desc, np.nan)
        imputer = SimpleImputer(strategy='median')
        D_train = imputer.fit_transform(D_train)
        D_test = imputer.transform(D_test)
        scaler = StandardScaler()
        D_train_s = scaler.fit_transform(D_train)
        D_test_s = scaler.transform(D_test)
        p = min(PCA_COMPONENTS, D_train_s.shape[0] - 2, D_train_s.shape[1])
        pca = PCA(n_components=p, random_state=0)
        T_train = pca.fit_transform(D_train_s)
        T_test = pca.transform(D_test_s)
        cov_inv = np.linalg.pinv(T_train.T @ T_train)
        h_train = np.einsum('ij,jk,ik->i', T_train, cov_inv, T_train)
        h_test = np.einsum('ij,jk,ik->i', T_test, cov_inv, T_test)
        mse = float(np.mean(train_resid ** 2))
        n = T_train.shape[0]
        h_star = 3 * (p + 1) / n
        R_test = test_resid / np.sqrt(mse * (1 + h_test))

        williams_out[gas] = {
            'n_pca_components': int(p), 'n_train': int(n), 'h_star': float(h_star),
            'test_pct_outside_domain': float(np.mean(h_test > h_star) * 100),
            'test_pct_outlier': float(np.mean(np.abs(R_test) > 3) * 100),
        }
        print(f'{gas} ({PROSPECTIVE_MODEL_PER_GAS[gas]}): holdout R2={metrics(y_test, test_pred)["R2"]:.3f} | '
              f'{williams_out[gas]["test_pct_outside_domain"]:.1f}% outside domain, '
              f'{williams_out[gas]["test_pct_outlier"]:.1f}% outlier', flush=True)
    return parity_out, williams_out


def classify_type(name, smiles):
    s = str(smiles)
    is_blend = ('COPOLYMER' in s or 'BLEND' in s or 'GRAFT' in s or 'PRECURSOR' in s or '|' in s)
    n = str(name).lower()
    is_modified = any(k in n for k in ['crosslink', 'carboniz', 'xpim', 'cms@', '@900', '@800', '@700', '@600'])
    if is_blend and is_modified:
        return 'blend_and_modified'
    if is_blend:
        return 'blend_copolymer'
    if is_modified:
        return 'crosslinked_modified_carbonized'
    return 'neat'


def subgroup_by_type(trainA, X_trainA_fing, holdout, X_holdout_fing):
    holdout = holdout.copy()
    holdout['PolymerType'] = [classify_type(n, s) for n, s in zip(holdout['Name'], holdout['Smiles'])]
    results = {}
    for gas in GASES:
        col = f'log10_{gas}'
        tmask = trainA[col].notna()
        X_train = X_trainA_fing[tmask.values]
        y_train = trainA.loc[tmask, col].values.astype(float)
        model = MODELS[PROSPECTIVE_MODEL_PER_GAS[gas]]()
        model.fit(X_train, y_train)

        gas_out = {}
        hmask_all = holdout[gas].notna()
        for cat in ['neat', 'blend_copolymer', 'crosslinked_modified_carbonized', 'blend_and_modified']:
            cmask = (holdout['PolymerType'] == cat) & hmask_all
            n = int(cmask.sum())
            if n < 3:
                gas_out[cat] = {'n': n, 'R2': None, 'MAE': None}
                continue
            Xc = X_holdout_fing[cmask.values]
            yc = np.log10(holdout.loc[cmask, gas].values.astype(float))
            pred = np.asarray(model.predict(Xc)).ravel()
            m = metrics(yc, pred)
            gas_out[cat] = {'n': n, 'R2': m['R2'], 'MAE': m['MAE']}
        results[gas] = {'model': PROSPECTIVE_MODEL_PER_GAS[gas], 'by_type': gas_out}
    return results


def canon_pv(smi):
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


def polyverse_eval(trainA, X_trainA_fing):
    pv = pd.read_csv('data/polyverse_master_transport.csv')
    pexp = pv[pv['property'].str.startswith('p_exp_') & (pv['property'] != 'p_exp_H2O')].copy()
    pexp['gas'] = pexp['property'].str.replace('p_exp_', '', regex=False)
    pexp['canon'] = pexp['p_csmiles'].apply(canon_pv)
    pexp = pexp.dropna(subset=['canon'])
    pexp['permeability_barrer'] = pexp['unscaled_value'] * 1e10
    pexp['log10_barrer'] = np.log10(pexp['permeability_barrer'])

    train_canon = set(c for c in (canon_pv(s) for s in trainA['Smiles'].dropna().unique()) if c)
    holdout = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    holdout = holdout[holdout['DuplicateStatus'] != 'fully_duplicate']
    hsingle = holdout[~holdout['Smiles'].str.contains(r'\||COPOLYMER|BLEND|GRAFT|PRECURSOR', regex=True, na=False)]
    holdout_canon = set(c for c in (canon_pv(s) for s in hsingle['Smiles'].dropna().unique()) if c)
    novel_mask = ~pexp['canon'].isin(train_canon) & ~pexp['canon'].isin(holdout_canon)
    novel = pexp[novel_mask].copy()

    results = {}
    for gas in GASES:
        col = f'log10_{gas}'
        tmask = trainA[col].notna()
        X_train = X_trainA_fing[tmask.values]
        y_train = trainA.loc[tmask, col].values.astype(float)
        m = MODELS[PROSPECTIVE_MODEL_PER_GAS[gas]]()
        m.fit(X_train, y_train)

        g = novel[novel['gas'] == gas].copy()
        g = g.dropna(subset=['log10_barrer'])
        g = g[np.isfinite(g['log10_barrer'])]
        fps = g['canon'].apply(morgan_fp)
        valid = fps.notna()
        g = g[valid.values]
        X_g = np.vstack(fps[valid].values)
        y_g = g['log10_barrer'].values.astype(float)
        pred = np.asarray(m.predict(X_g)).ravel()
        met = metrics(y_g, pred)
        results[gas] = {'model': PROSPECTIVE_MODEL_PER_GAS[gas], 'n': int(len(y_g)), 'R2': met['R2'], 'MAE': met['MAE']}
    return results


def selectivity_eval(trainA, X_trainA_fing, holdout, X_holdout_fing):
    PAIRS = [('CO2', 'CH4'), ('CO2', 'N2'), ('O2', 'N2'), ('H2', 'CO2')]
    fitted, pred_full = {}, {}
    for gas in set(g for pair in PAIRS for g in pair):
        col = f'log10_{gas}'
        tmask = trainA[col].notna()
        X_tr = X_trainA_fing[tmask.values]
        y_tr = trainA.loc[tmask, col].values.astype(float)
        m = MODELS[PROSPECTIVE_MODEL_PER_GAS[gas]]()
        m.fit(X_tr, y_tr)
        fitted[gas] = m
        pred_full[gas] = np.asarray(m.predict(X_holdout_fing)).ravel()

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
        r2 = metrics(log_meas_sel, log_pred_sel)['R2']
        mae = metrics(log_meas_sel, log_pred_sel)['MAE']
        rho, pval = spearmanr(meas_sel, pred_sel)
        k = max(1, int(np.ceil(0.10 * n)))
        true_top = set(np.argsort(-meas_sel)[:k])
        pred_top = set(np.argsort(-pred_sel)[:k])
        hit_rate = len(true_top & pred_top) / k
        results[f'{a}_{b}'] = {
            'n': n, 'model_A': PROSPECTIVE_MODEL_PER_GAS[a], 'model_B': PROSPECTIVE_MODEL_PER_GAS[b],
            'R2_log_selectivity': r2, 'MAE_log_selectivity': mae,
            'spearman_rho': float(rho), 'spearman_p': float(pval),
            'top_decile_k': k, 'top_decile_hit_rate': hit_rate,
        }
    return results


def main():
    trainA, X_trainA_fing, X_trainA_desc, holdout, X_holdout_fing, X_holdout_desc = load_core()

    print('=== Parity + Williams (prospective models) ===', flush=True)
    parity_out, williams_out = parity_and_williams(
        trainA, X_trainA_fing, X_trainA_desc, holdout, X_holdout_fing, X_holdout_desc)
    with open('data/parity_data_prospective.json', 'w') as f:
        json.dump(parity_out, f)
    with open('data/williams_leverage_prospective.json', 'w') as f:
        json.dump(williams_out, f)

    print('=== Material-type stratification (prospective models) ===', flush=True)
    subgroup_out = subgroup_by_type(trainA, X_trainA_fing, holdout, X_holdout_fing)
    with open('data/subgroup_by_polymer_type_prospective.json', 'w') as f:
        json.dump(subgroup_out, f, indent=2)
    for gas in GASES:
        print(gas, subgroup_out[gas]['model'], subgroup_out[gas]['by_type'], flush=True)

    print('=== polyVERSE second holdout (prospective models) ===', flush=True)
    pv_out = polyverse_eval(trainA, X_trainA_fing)
    with open('data/polyverse_second_holdout_results_prospective.json', 'w') as f:
        json.dump(pv_out, f, indent=2)
    for gas in GASES:
        print(gas, pv_out[gas], flush=True)

    print('=== Selectivity analysis (prospective models) ===', flush=True)
    sel_out = selectivity_eval(trainA, X_trainA_fing, holdout, X_holdout_fing)
    with open('data/robeson_selectivity_analysis_prospective.json', 'w') as f:
        json.dump(sel_out, f, indent=2)
    for k, v in sel_out.items():
        print(k, v, flush=True)

    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
