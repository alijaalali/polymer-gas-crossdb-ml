"""
Three additional validation protocols, run on top of the main train-on-all-
of-Dataset-A/test-on-external-holdout protocol. These three test whether the
generalization gap already shows up WITHIN
Dataset A itself, under three different, independent splitting logics, so
the central finding doesn't rest on one specific split:

1. Source/reference-cluster holdout: 5-fold GroupKFold grouped by literature
   Reference (not the plain row-level KFold used for the main CV number) --
   the same pseudo-replication guard already used for the bootstrap, applied
   here to cross-validation itself. All 18 models, both feature sets'
   worth of fairness isn't needed here (fingerprint only, matching the main
   benchmark).
2. Temporal holdout: train on Dataset A rows published in or before 2005,
   test on rows published after 2005 -- a real, if imperfect, cutoff chosen
   from Dataset A's own year distribution (roughly a 60/40 pre/post split
   once per-gas missingness is accounted for), not an arbitrary round
   number. All 18 models.
3. Polymer-family holdout: PIM-type ladder polymers (identified directly
   from Dataset A's own `Name` column -- "intrinsic microporosity",
   "spirobisindane", "PIM", "ladder", "Trip", "dioxin") vs. everything
   else, tested in BOTH directions. The PIM-type bucket is small (46-53
   rows depending on gas), so only the already-identified best model per
   gas is used here (matching the committee/leverage scripts' own
   precedent for small-n analyses), and the train-on-PIM/test-on-non-PIM
   direction is reported with an explicit small-n caveat rather than
   suppressed.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import sys
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, 'scripts')
from benchmark_models import MODELS, GASES, metrics, load_fing

BEST_MODEL_PER_GAS = {
    'He': 'PLS', 'H2': 'PLS', 'O2': 'Ridge',
    'N2': 'GradientBoosting', 'CO2': 'GradientBoosting', 'CH4': 'MLP',
}
TEMPORAL_CUTOFF_YEAR = 2005


def _single_threaded(model):
    for attr in ('n_jobs', 'thread_count'):
        if hasattr(model, attr):
            try:
                setattr(model, attr, 1)
            except Exception:
                pass
    return model


def source_cluster_cv(X, y, refs, n_splits=5):
    uniq_refs = np.unique(refs)
    n_splits_eff = min(n_splits, len(uniq_refs))
    gkf = GroupKFold(n_splits=n_splits_eff)
    oof_pred = np.full_like(y, np.nan)
    fold_metrics = {}
    for model_name, builder in MODELS.items():
        oof = np.zeros_like(y)
        fold_m = []
        try:
            for tr_idx, va_idx in gkf.split(X, y, groups=refs):
                m = _single_threaded(builder())
                m.fit(X[tr_idx], y[tr_idx])
                pred = np.asarray(m.predict(X[va_idx])).ravel()
                oof[va_idx] = pred
                fold_m.append(metrics(y[va_idx], pred))
            pooled = metrics(y, oof)
            mean_of_folds = {k: float(np.mean([fm[k] for fm in fold_m if not np.isnan(fm[k])]))
                              if any(not np.isnan(fm[k]) for fm in fold_m) else float('nan')
                              for k in pooled}
            fold_metrics[model_name] = {'pooled': pooled, 'mean_of_folds': mean_of_folds}
        except Exception as e:
            fold_metrics[model_name] = {'error': str(e)}
    return fold_metrics


def temporal_holdout(X, y, years, cutoff):
    train_mask = years <= cutoff
    test_mask = years > cutoff
    out = {}
    for model_name, builder in MODELS.items():
        try:
            m = _single_threaded(builder())
            m.fit(X[train_mask], y[train_mask])
            pred = np.asarray(m.predict(X[test_mask])).ravel()
            out[model_name] = metrics(y[test_mask], pred)
        except Exception as e:
            out[model_name] = {'error': str(e)}
    return out, int(train_mask.sum()), int(test_mask.sum())


def family_holdout(X, y, pim_mask, model_name):
    builder = MODELS[model_name]
    results = {}
    # Direction 1: train non-PIM, test PIM (matches this study's primary
    # structural-novelty framing -- this is the primary, trustworthy direction)
    m1 = _single_threaded(builder())
    m1.fit(X[~pim_mask], y[~pim_mask])
    pred1 = np.asarray(m1.predict(X[pim_mask])).ravel()
    results['train_nonPIM_test_PIM'] = {
        'metrics': metrics(y[pim_mask], pred1),
        'n_train': int((~pim_mask).sum()), 'n_test': int(pim_mask.sum()),
    }
    # Direction 2: train PIM, test non-PIM -- small-n training set, report
    # with an explicit caveat rather than suppress
    m2 = _single_threaded(builder())
    m2.fit(X[pim_mask], y[pim_mask])
    pred2 = np.asarray(m2.predict(X[~pim_mask])).ravel()
    results['train_PIM_test_nonPIM'] = {
        'metrics': metrics(y[~pim_mask], pred2),
        'n_train': int(pim_mask.sum()), 'n_test': int((~pim_mask).sum()),
        'caveat': 'small training set (n<60) -- treat as exploratory, not a robust estimate',
    }
    return results


def main():
    t0 = time.time()
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    _, X_trainA_fing = load_fing('data/datasetA_fing_recomputed.csv')
    pim_mask_all = trainA['Name'].str.contains(
        'intrinsic microporosity|spirobisindane|PIM|ladder|Trip|dioxin',
        case=False, na=False, regex=True,
    ).values

    out = {'source_cluster_cv': {}, 'temporal_holdout': {}, 'family_holdout': {}}
    for gas in GASES:
        col = f'log10_{gas}'
        mask = trainA[col].notna()
        X = X_trainA_fing[mask.values]
        y = trainA.loc[mask, col].values.astype(float)
        refs = trainA.loc[mask, 'Reference'].values
        years = trainA.loc[mask, 'Year'].values
        pim_mask = pim_mask_all[mask.values]

        print(f'--- {gas}: n={len(y)} ---', flush=True)

        sc = source_cluster_cv(X, y, refs)
        out['source_cluster_cv'][gas] = sc
        best = BEST_MODEL_PER_GAS[gas]
        print(f'{gas} source-cluster CV ({best}): pooled R2='
              f'{sc[best]["pooled"]["R2"]:.3f}, mean-of-folds R2='
              f'{sc[best]["mean_of_folds"]["R2"]:.3f}', flush=True)

        th, n_tr, n_te = temporal_holdout(X, y, years, TEMPORAL_CUTOFF_YEAR)
        out['temporal_holdout'][gas] = {'results': th, 'n_train': n_tr, 'n_test': n_te,
                                          'cutoff_year': TEMPORAL_CUTOFF_YEAR}
        print(f'{gas} temporal holdout ({best}, n_train={n_tr}, n_test={n_te}): '
              f'R2={th[best]["R2"]:.3f}', flush=True)

        fh = family_holdout(X, y, pim_mask, best)
        out['family_holdout'][gas] = {'model': best, **fh}
        print(f'{gas} family holdout ({best}): nonPIM->PIM R2='
              f'{fh["train_nonPIM_test_PIM"]["metrics"]["R2"]:.3f} '
              f'(n_test={fh["train_nonPIM_test_PIM"]["n_test"]}), PIM->nonPIM R2='
              f'{fh["train_PIM_test_nonPIM"]["metrics"]["R2"]:.3f} '
              f'(n_train={fh["train_PIM_test_nonPIM"]["n_train"]}, exploratory)', flush=True)

    with open('data/additional_validation_protocols.json', 'w') as f:
        json.dump(out, f, indent=2)
    print(f'Done in {time.time()-t0:.1f}s. Wrote data/additional_validation_protocols.json')


if __name__ == '__main__':
    main()
