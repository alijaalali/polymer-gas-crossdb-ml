"""
Validation-pipeline redesign addressing four related reviewer concerns together:

1. Model selection using the external holdout is retrospective, not prospective.
   Fix: select each gas's model using Dataset A's own CV performance alone (never
   the holdout), then evaluate that locked choice on the holdout exactly once.
   Both the prospective (CV-selected) and retrospective (holdout-selected,
   best-case) results are reported side by side.
2. Repeated polymers can inflate row-level CV. Fix: add polymer-identity-grouped
   and chemical-cluster-grouped CV (GroupKFold), alongside the existing
   literature-source-grouped CV.
3. The external holdout is concentrated in a few publications. Fix: report
   row-weighted, polymer-weighted, and publication-weighted holdout performance,
   plus leave-one-publication-out sensitivity and an effective-independent-source
   count.
4. The bootstrap resamples training references, not the external population.
   Fix: add a second bootstrap that resamples HOLDOUT publications (with
   replacement), using the already-trained, already-fixed model -- no refitting,
   this quantifies test-set sampling uncertainty, not training-set sensitivity.
"""
import json
import time
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import DataStructs
from sklearn.model_selection import GroupKFold
import sys
sys.path.insert(0, 'scripts')
from benchmark_models import MODELS, GASES, metrics, load_fing

BEST_MODEL_PER_GAS_RETROSPECTIVE = {
    'He': 'PLS', 'H2': 'PLS', 'O2': 'Ridge',
    'N2': 'GradientBoosting', 'CO2': 'GradientBoosting', 'CH4': 'MLP',
}
N_BOOT = 2000


def load_desc(path):
    df = pd.read_csv(path)
    return df.drop(columns=['Name', 'n_components'], errors='ignore').values.astype(float)


def butina_clusters(smiles_list, cutoff=0.4):
    from rdkit.ML.Cluster import Butina
    fps = []
    for smi in smiles_list:
        m = Chem.MolFromSmiles(smi)
        fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None)
    valid_idx = [i for i, f in enumerate(fps) if f is not None]
    valid_fps = [fps[i] for i in valid_idx]
    n = len(valid_fps)
    dists = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(valid_fps[i], valid_fps[:i])
        dists.extend([1 - s for s in sims])
    clusters = Butina.ClusterData(dists, n, cutoff, isDistData=True)
    cluster_id = np.full(len(smiles_list), -1, dtype=int)
    for cid, members in enumerate(clusters):
        for m in members:
            cluster_id[valid_idx[m]] = cid
    for i in range(len(cluster_id)):
        if cluster_id[i] == -1:
            cluster_id[i] = cluster_id.max() + 1
    return cluster_id


def grouped_cv_r2(X, y, groups, builder, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    preds = np.zeros_like(y)
    for tr, va in gkf.split(X, y, groups):
        m = builder()
        m.fit(X[tr], y[tr])
        preds[va] = np.asarray(m.predict(X[va])).ravel()
    return metrics(y, preds)['R2']


def main():
    t0 = time.time()
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    _, X_trainA_fing = load_fing('data/datasetA_fing_recomputed.csv')

    dup = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    _, X_holdout_all = load_fing('data/holdout_fing.csv')
    keep183 = (dup['DuplicateStatus'] != 'fully_duplicate').values
    holdout = dup[keep183].reset_index(drop=True)
    X_holdout = X_holdout_all[keep183]

    bench = json.load(open('data/benchmark_results_fing_deduped.json'))

    out = {'prospective_vs_retrospective': {}, 'grouped_cv': {}, 'publication_weighting': {},
           'external_source_bootstrap': {}}

    for gas in GASES:
        col = f'log10_{gas}'
        tmask = trainA[col].notna()
        X_train = X_trainA_fing[tmask.values]
        y_train = trainA.loc[tmask, col].values.astype(float)
        smiles_train = trainA.loc[tmask, 'Smiles'].values
        refs_train = trainA.loc[tmask, 'Reference'].values

        hmask = holdout[col.replace('log10_', '')].notna() if False else holdout[gas].notna()
        X_test = X_holdout[hmask.values]
        y_test = np.log10(holdout.loc[hmask, gas].values.astype(float))
        refs_test = holdout.loc[hmask, 'Reference'].values

        # ---- 1. Prospective vs retrospective model selection ----
        valid = {m: v for m, v in bench[gas].items() if 'cv_5fold_mean_of_folds' in v}
        prospective_model = max(valid, key=lambda m: valid[m]['cv_5fold_mean_of_folds']['R2'])
        retrospective_model = BEST_MODEL_PER_GAS_RETROSPECTIVE[gas]

        prosp_builder = MODELS[prospective_model]
        m_prosp = prosp_builder()
        m_prosp.fit(X_train, y_train)
        pred_prosp = np.asarray(m_prosp.predict(X_test)).ravel()

        rng = np.random.default_rng(0)
        uniq_refs = np.unique(refs_train)
        boot_r2 = []
        for _ in range(N_BOOT):
            sampled_refs = rng.choice(uniq_refs, size=len(uniq_refs), replace=True)
            mask = np.isin(refs_train, sampled_refs)
            if mask.sum() < 10:
                continue
            try:
                m = prosp_builder()
                m.fit(X_train[mask], y_train[mask])
                p = np.asarray(m.predict(X_test)).ravel()
                boot_r2.append(metrics(y_test, p)['R2'])
            except Exception:
                continue
        ci_lo, ci_hi = np.percentile(boot_r2, [2.5, 97.5]) if boot_r2 else (float('nan'), float('nan'))

        out['prospective_vs_retrospective'][gas] = {
            'prospective_model': prospective_model,
            'prospective_cv_r2': valid[prospective_model]['cv_5fold_mean_of_folds']['R2'],
            'prospective_holdout_r2': metrics(y_test, pred_prosp)['R2'],
            'prospective_holdout_r2_ci': [float(ci_lo), float(ci_hi)],
            'retrospective_model': retrospective_model,
            'retrospective_holdout_r2': valid[retrospective_model]['external_holdout']['R2'],
        }
        print(gas, 'prospective:', prospective_model, 'R2=%.3f' % metrics(y_test, pred_prosp)['R2'],
              'CI', [round(ci_lo, 3), round(ci_hi, 3)],
              '| retrospective:', retrospective_model,
              'R2=%.3f' % valid[retrospective_model]['external_holdout']['R2'], flush=True)

        # ---- 2. Grouped CV: polymer-identity and chemical-cluster ----
        retro_builder = MODELS[retrospective_model]
        struct_id = pd.factorize(smiles_train)[0]
        r2_structure_grouped = grouped_cv_r2(X_train, y_train, struct_id, retro_builder)

        uniq_smiles = pd.unique(smiles_train)
        cl = butina_clusters(list(uniq_smiles), cutoff=0.4)
        smi_to_cluster = dict(zip(uniq_smiles, cl))
        cluster_groups = np.array([smi_to_cluster[s] for s in smiles_train])
        r2_cluster_grouped = grouped_cv_r2(X_train, y_train, cluster_groups, retro_builder)

        out['grouped_cv'][gas] = {
            'model': retrospective_model,
            'polymer_identity_grouped_r2': r2_structure_grouped,
            'n_unique_polymers': int(len(np.unique(struct_id))),
            'chemical_cluster_grouped_r2': r2_cluster_grouped,
            'n_chemical_clusters': int(len(np.unique(cluster_groups))),
        }
        print(gas, 'polymer-identity-grouped R2=%.3f' % r2_structure_grouped,
              '(%d unique polymers) | chemical-cluster-grouped R2=%.3f (%d clusters)' %
              (len(np.unique(struct_id)), r2_cluster_grouped, len(np.unique(cluster_groups))), flush=True)

        # ---- 3 & 4. Publication weighting + external-source bootstrap (retrospective model) ----
        m_retro = retro_builder()
        m_retro.fit(X_train, y_train)
        pred_retro = np.asarray(m_retro.predict(X_test)).ravel()
        resid = pred_retro - y_test

        row_r2 = metrics(y_test, pred_retro)['R2']
        row_mae = metrics(y_test, pred_retro)['MAE']
        uniq_test_refs = np.unique(refs_test)
        # Publication-weighted MAE, not R2: R2 is numerically unstable for small
        # per-publication groups (near-zero within-group variance makes R2 blow up
        # to large negative values even for a small absolute error -- confirmed
        # empirically here, e.g. single-publication R2 as extreme as -8500 for a
        # 3-4-row group), so MAE (bounded, well-behaved regardless of within-group
        # variance) is the correct metric for this specific weighting comparison.
        per_pub_mae = {}
        for ref in uniq_test_refs:
            m = refs_test == ref
            if m.sum() < 1:
                continue
            per_pub_mae[ref] = metrics(y_test[m], pred_retro[m])['MAE']
        pub_weighted_mae = float(np.mean(list(per_pub_mae.values()))) if per_pub_mae else None
        # polymer-weighted MAE: average each unique polymer NAME's own MAE first
        # (collapsing repeat conditions for the same polymer), then average across
        # polymers, so one polymer measured under many conditions does not
        # dominate the row-weighted average the way it otherwise would.
        names_test = holdout.loc[hmask, 'Name'].values
        per_polymer_mae = {}
        for name in np.unique(names_test):
            m = names_test == name
            per_polymer_mae[name] = metrics(y_test[m], pred_retro[m])['MAE']
        polymer_weighted_mae = float(np.mean(list(per_polymer_mae.values())))

        # effective independent sources (inverse Simpson index on row share per publication)
        counts = pd.Series(refs_test).value_counts()
        shares = counts / counts.sum()
        eff_n_sources = float(1.0 / np.sum(shares ** 2))

        # leave-one-publication-out: drop each publication's rows, recompute R2 on the rest
        loo = {}
        for ref in uniq_test_refs:
            m = refs_test != ref
            if m.sum() < 10:
                continue
            loo[ref] = metrics(y_test[m], pred_retro[m])['R2']
        loo_r2_range = [float(min(loo.values())), float(max(loo.values()))] if loo else None

        # external-source bootstrap: resample TEST publications with replacement,
        # same fixed, already-trained model, no refitting -- quantifies test-set
        # sampling uncertainty, distinct from the existing training-reference bootstrap.
        rng2 = np.random.default_rng(1)
        ext_boot_r2 = []
        for _ in range(N_BOOT):
            sampled = rng2.choice(uniq_test_refs, size=len(uniq_test_refs), replace=True)
            idx = np.concatenate([np.where(refs_test == r)[0] for r in sampled])
            if len(idx) < 10:
                continue
            ext_boot_r2.append(metrics(y_test[idx], pred_retro[idx])['R2'])
        ext_ci = np.percentile(ext_boot_r2, [2.5, 97.5]) if ext_boot_r2 else (float('nan'), float('nan'))

        out['publication_weighting'][gas] = {
            'model': retrospective_model,
            'row_weighted_r2': row_r2,
            'row_weighted_mae': row_mae,
            'publication_weighted_mae': pub_weighted_mae,
            'polymer_weighted_mae': polymer_weighted_mae,
            'n_publications': int(len(uniq_test_refs)),
            'n_unique_polymers_holdout': int(len(np.unique(names_test))),
            'effective_n_independent_sources': eff_n_sources,
            'leave_one_pub_out_r2_range': loo_r2_range,
        }
        out['external_source_bootstrap'][gas] = {
            'model': retrospective_model,
            'point_r2': row_r2,
            'external_source_bootstrap_ci': [float(ext_ci[0]), float(ext_ci[1])],
        }
        print(gas, 'row-MAE=%.3f pub-weighted-MAE=%.3f polymer-weighted-MAE=%.3f eff_n_sources=%.1f (of %d pubs) | '
              'LOO R2 range=%s | external-source-bootstrap R2 CI=%s' %
              (row_mae, pub_weighted_mae, polymer_weighted_mae, eff_n_sources,
               len(uniq_test_refs), loo_r2_range, [round(ext_ci[0], 3), round(ext_ci[1], 3)]), flush=True)

    with open('data/validation_redesign.json', 'w') as f:
        json.dump(out, f, indent=2)
    print(f'Done in {time.time()-t0:.1f}s. Wrote data/validation_redesign.json')


if __name__ == '__main__':
    main()
