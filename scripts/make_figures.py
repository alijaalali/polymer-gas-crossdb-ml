"""
Generate the core result figures once all analysis components have finished.
Run after bootstrap_results_fing.json and learning_curves.json exist.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GASES = ['He', 'H2', 'O2', 'N2', 'CO2', 'CH4']
GASLABEL = {'He': 'He', 'H2': 'H$_2$', 'O2': 'O$_2$', 'N2': 'N$_2$', 'CO2': 'CO$_2$', 'CH4': 'CH$_4$'}

def fig_main_result():
    point = json.load(open('data/benchmark_results_fing_deduped.json'))
    boot = json.load(open('data/bootstrap_results_fing.json')) if __import__('os').path.exists('data/bootstrap_results_fing.json') else None

    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.35
    x = np.arange(len(GASES))
    cv_vals, ho_vals, ho_lo, ho_hi, best_models = [], [], [], [], []
    for gas in GASES:
        models = [(m, r['external_holdout']['R2'], r['cv_5fold_within_datasetA']['R2'])
                  for m, r in point[gas].items() if 'error' not in r]
        models.sort(key=lambda t: -t[1])
        best_name, best_ho, best_cv = models[0]
        best_models.append(best_name)
        cv_vals.append(best_cv)
        ho_vals.append(best_ho)
        if boot and gas in boot and best_name in boot[gas] and boot[gas][best_name]['R2']:
            ho_lo.append(best_ho - boot[gas][best_name]['R2']['ci_2.5'])
            ho_hi.append(boot[gas][best_name]['R2']['ci_97.5'] - best_ho)
        else:
            ho_lo.append(0); ho_hi.append(0)

    ax.bar(x - width/2, cv_vals, width, label='5-fold CV within Dataset A', color='tab:blue', alpha=0.7)
    ax.bar(x + width/2, ho_vals, width, yerr=[ho_lo, ho_hi], capsize=4,
           label='External literature holdout (best model)', color='tab:red', alpha=0.8)
    for i, name in enumerate(best_models):
        label_y = ho_vals[i] + ho_hi[i] + 0.04
        ax.text(x[i] + width/2, label_y, name, ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([GASLABEL[g] for g in GASES])
    ax.set_ylabel('R$^2$')
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.set_ylim(min(cv_vals + ho_vals + [h - lo for h, lo in zip(ho_vals, ho_lo)]) - 0.15,
                max(cv_vals + ho_vals) + 0.25)
    ax.legend(loc='lower left')
    ax.set_title('In-distribution vs. out-of-lineage generalization (95% CI from source-level cluster bootstrap)')
    plt.tight_layout()
    plt.savefig('figures/main_result_r2.png', dpi=200)
    print('wrote figures/main_result_r2.png')

def fig_learning_curves():
    lc = json.load(open('data/learning_curves.json'))
    fig, axes = plt.subplots(3, 2, figsize=(12, 15), sharey=False)
    for ax, gas in zip(axes.ravel(), GASES):
        if gas not in lc:
            continue
        for model_name, fracs in lc[gas].items():
            xs = sorted(float(f) for f in fracs)
            ys = [fracs[str(f)]['mean_R2'] if str(f) in fracs else fracs[f]['mean_R2'] for f in xs]
            ax.plot(xs, ys, marker='o', markersize=3, label=model_name)
        ax.set_title(GASLABEL[gas])
        ax.set_xlabel('Fraction of Dataset A sources used')
        ax.set_ylabel('External holdout R$^2$')
    axes.ravel()[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig('figures/learning_curves.png', dpi=200)
    print('wrote figures/learning_curves.png')

def fig_subgroup():
    df = pd.read_csv('data/subgroup_error_analysis.csv')
    fig, ax = plt.subplots(figsize=(10, 6))
    pivot = df.groupby(['gas', 'family'])['abs_residual'].mean().unstack()
    pivot = pivot.reindex([g for g in GASES if g in pivot.index])
    pivot.index = [GASLABEL.get(g, g) for g in pivot.index]
    pivot.plot(kind='bar', ax=ax)
    ax.set_ylabel('MAE (log$_{10}$ Barrer)')
    ax.set_title('Holdout error by polymer family (best model per gas)')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig('figures/subgroup_error_by_family.png', dpi=200)
    print('wrote figures/subgroup_error_by_family.png')

def fig_calibration():
    cal = json.load(open('data/calibration_results.json'))
    fig, ax = plt.subplots(figsize=(6, 6))
    nominal = [0.5, 0.683, 0.9, 0.95]
    for method, color in [('GaussianProcess', 'tab:blue'), ('RandomForest_ensemble_spread', 'tab:orange')]:
        all_emp = np.array([[cal[gas][method][str(n)] for n in nominal] for gas in GASES if gas in cal])
        mean_emp = all_emp.mean(axis=0)
        ax.plot(nominal, mean_emp, marker='o', label=method, color=color)
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    ax.set_xlabel('Nominal coverage')
    ax.set_ylabel('Empirical coverage (mean across gases)')
    ax.legend()
    ax.set_title('UQ calibration on the external holdout')
    plt.tight_layout()
    plt.savefig('figures/calibration_curves.png', dpi=200)
    print('wrote figures/calibration_curves.png')

def fig_parity():
    """Predicted-vs-experimental parity plots, train (5-fold out-of-fold CV,
    not optimistic in-sample) overlaid with the real external holdout, one
    panel per gas -- same visualization style as Salehi/Rahmani/Atashrouz,
    Int. J. Hydrogen Energy 48, 33260 (2023) Fig. 7/8, adapted to this
    paper's own CV-based validation design instead of a single random split."""
    parity = json.load(open('data/parity_data.json'))
    fig, axes = plt.subplots(3, 2, figsize=(11, 16))
    for ax, gas in zip(axes.flat, GASES):
        if gas not in parity:
            ax.axis('off')
            continue
        d = parity[gas]
        tr_true, tr_pred = np.array(d['train_true']), np.array(d['train_pred_cv'])
        te_true, te_pred = np.array(d['test_true']), np.array(d['test_pred'])
        ax.scatter(tr_true, tr_pred, s=14, alpha=0.5, color='tab:blue',
                   label='Train (5-fold out-of-fold CV)')
        ax.scatter(te_true, te_pred, s=18, alpha=0.7, color='tab:red',
                   label='External holdout (test)')
        lo = min(tr_true.min(), te_true.min(), tr_pred.min(), te_pred.min())
        hi = max(tr_true.max(), te_true.max(), tr_pred.max(), te_pred.max())
        ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
        ax.set_title(f'{GASLABEL[gas]} ({d["model"]})')
        ax.set_xlabel('Experimental log$_{10}$(Barrer)')
        ax.set_ylabel('Predicted log$_{10}$(Barrer)')
        if gas == GASES[0]:
            ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig('figures/parity_plots.png', dpi=200)
    print('wrote figures/parity_plots.png')


def fig_williams():
    """Williams plot (hat-matrix leverage vs. standardized residual) on a
    20-component PCA of the RDKit descriptors, applicability-domain cutoff
    H*=3(p+1)/n -- same diagnostic style as Salehi/Rahmani/Atashrouz 2023
    Fig. 9, applied here to quantify whether the already-identified
    worst-predicted chemistries (Troger's-base, CANAL ladders) are also
    geometrically outside the training domain by this independent metric.

    Standardized residuals are recomputed here (not read from the stored
    test_std_resid field) with a floored denominator: the classical formula
    R_i = e_i / sqrt(MSE*(1-h_i)) assumes h_i<1, which is guaranteed for
    TRAINING points (trace(H)=p is an identity of the projection matrix) but
    NOT for held-out points projected into the same space -- several holdout
    points here have h>1 (itself a real, meaningful signal: a structure
    whose leverage exceeds what any training point could have at all, i.e.
    genuinely far outside the training domain), and dividing by sqrt(1-h)
    near or past h=1 blew up to residuals in the thousands in an earlier,
    unusable version of this figure. Flooring (1-h) at 0.01 caps the
    denominator's shrink to a 10x inflation, which still clearly flags these
    points as extreme (|R|>>3) without the nonsensical magnitude."""
    wl = json.load(open('data/williams_leverage.json'))
    parity = json.load(open('data/parity_data.json'))
    fig, axes = plt.subplots(3, 2, figsize=(11, 16))
    for ax, gas in zip(axes.flat, GASES):
        if gas not in wl:
            ax.axis('off')
            continue
        d = wl[gas]
        p = parity[gas]
        h_star = d['h_star']
        mse = d['mse_train_residuals']

        def std_resid(residual, h):
            denom = np.sqrt(mse * np.clip(1 - np.asarray(h), 0.01, None))
            return np.asarray(residual) / denom

        train_h = np.array(d['train_hat'])
        test_h = np.array(d['test_hat'])
        train_R = std_resid(p['train_residual_cv'], train_h)
        test_R = std_resid(p['test_residual'], test_h)

        pct_outside = float(np.mean(test_h > h_star) * 100)
        pct_outlier = float(np.mean(np.abs(test_R) > 3) * 100)

        ax.scatter(train_h, train_R, s=14, alpha=0.4, color='tab:blue', label='Train')
        ax.scatter(test_h, test_R, s=18, alpha=0.7, color='tab:red', label='Holdout')
        ax.axvline(h_star, color='magenta', lw=1.2)
        ax.axhline(3, color='gray', ls=':', lw=1)
        ax.axhline(-3, color='gray', ls=':', lw=1)
        ax.set_title(f'{GASLABEL[gas]}: {pct_outside:.0f}% holdout outside domain, '
                     f'{pct_outlier:.0f}% outlier')
        ax.set_xlabel('Hat value (leverage)')
        ax.set_ylabel('Standardized residual (denominator floored at 0.01)')
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig('figures/williams_plot.png', dpi=200)
    print('wrote figures/williams_plot.png')


def fig_taylor():
    """Taylor diagram per gas: standard deviation and correlation of every
    committee member plus the CMIS blend, all relative to the true holdout
    values -- same diagnostic style as Salehi/Rahmani/Atashrouz, Int. J.
    Hydrogen Energy 118, 251 (2025) Fig. 8, which combines two metrics (and
    implicitly RMSE, via the law of cosines on this same plot) that no
    single bar chart shows at once.

    Each gas's top-5 committee members differ, so every panel gets its own
    legend with a FIXED, globally-consistent color per model name (not
    matplotlib's default per-axes color cycle) -- an earlier version shared
    one legend built from He's panel only, which silently mislabeled every
    other panel's colors (e.g. purple meant ExtraTrees for He but
    BayesianRidge for N2)."""
    cmis = json.load(open('data/cmis_results.json'))
    parity = json.load(open('data/parity_data.json'))

    all_model_names = sorted({m for gas in cmis for m in cmis[gas]['top5_models']})
    cmap = plt.get_cmap('tab20')
    color_map = {name: cmap(i % 20) for i, name in enumerate(all_model_names)}
    color_map['CMIS'] = 'black'

    fig, axes = plt.subplots(3, 2, figsize=(12, 17),
                              subplot_kw=dict(polar=True))
    for ax, gas in zip(axes.flat, GASES):
        if gas not in cmis:
            ax.axis('off')
            continue
        d = cmis[gas]
        points = [(name, np.array(d['individual_test_pred'][name])) for name in d['top5_models']]
        points.append(('CMIS', np.array(d['test_pred'])))

        y_true = np.array(parity[gas]['test_true'])
        ref_std = np.std(y_true)

        max_std = ref_std
        for name, p in points:
            std_p = np.std(p)
            corr = np.corrcoef(y_true, p)[0, 1]
            max_std = max(max_std, std_p)
            theta = np.arccos(np.clip(corr, -1, 1))
            marker = '^' if name == 'CMIS' else 'o'
            ax.scatter(theta, std_p, s=70, color=color_map[name], marker=marker, label=name)
        ax.scatter(0, ref_std, marker='*', s=200, color='red', label='Reference (true)', zorder=5)

        ax.set_thetamin(0)
        ax.set_thetamax(90)
        ax.set_rlim(0, max_std * 1.15)
        ax.set_xticks(np.arccos([1, 0.99, 0.95, 0.9, 0.8, 0.6, 0.3, 0]))
        ax.set_xticklabels(['1.0', '0.99', '0.95', '0.9', '0.8', '0.6', '0.3', '0'], fontsize=6)
        ax.set_title(f'{GASLABEL[gas]}: correlation (angle) vs. std. dev. (radius)', fontsize=9)
        ax.legend(loc='upper left', fontsize=8, framealpha=0.9)
    plt.tight_layout(h_pad=4, w_pad=3)
    plt.savefig('figures/taylor_diagram.png', dpi=200)
    print('wrote figures/taylor_diagram.png')


def fig_relative_deviation():
    """Signed log10 residual vs. true value, train (CV) and holdout overlaid,
    one panel per gas -- adapted from the same diagnostic idea as Salehi/
    Rahmani/Atashrouz 2025 Fig. 9 (deviation vs. magnitude), but plotted as
    the SIGNED LOG10 RESIDUAL rather than a back-transformed linear-scale
    percentage: this paper's targets span many orders of magnitude (unlike
    the reference paper's bounded 0-10 wt% hydrogen storage), so a percentage
    deviation blows up without bound for the large, expected log-scale
    misses this paper's whole thesis is about -- an earlier version of this
    figure clipped that percentage to +/-100%, which hid the true error size
    behind an artificial wall of points pinned at the clip boundary and was
    discarded as misleading. A signed log10 residual is already the paper's
    own native, bounded, physically meaningful error unit (1.0 = a 10x miss),
    and this view sharpens, continuously rather than via decile bins, this
    paper's own existing finding that the low-permeability regime is the
    worst-predicted for almost every gas (see RESULTS_SUMMARY.md section 4)."""
    parity = json.load(open('data/parity_data.json'))
    fig, axes = plt.subplots(3, 2, figsize=(11, 16))
    for ax, gas in zip(axes.flat, GASES):
        if gas not in parity:
            ax.axis('off')
            continue
        d = parity[gas]
        for true_key, resid_key, color, label in [
            ('train_true', 'train_residual_cv', 'tab:blue', 'Train (CV)'),
            ('test_true', 'test_residual', 'tab:red', 'Holdout'),
        ]:
            y_true_lin = 10 ** np.array(d[true_key])
            resid = np.array(d[resid_key])  # already log10(pred) - log10(true)
            ax.scatter(y_true_lin, resid, s=14, alpha=0.5, color=color, label=label)
        ax.set_xscale('log')
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xlabel('Experimental permeability (Barrer)')
        ax.set_ylabel('Residual, log$_{10}$(pred) $-$ log$_{10}$(true)')
        ax.set_title(f'{GASLABEL[gas]} ({d["model"]})')
        if gas == GASES[0]:
            ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig('figures/relative_deviation.png', dpi=200)
    print('wrote figures/relative_deviation.png')


if __name__ == '__main__':
    fig_main_result()
    import os
    if os.path.exists('data/learning_curves.json'):
        fig_learning_curves()
    fig_subgroup()
    fig_calibration()
    if os.path.exists('data/parity_data.json'):
        fig_parity()
        fig_relative_deviation()
    if os.path.exists('data/williams_leverage.json'):
        fig_williams()
    if os.path.exists('data/cmis_results.json') and os.path.exists('data/parity_data.json'):
        fig_taylor()
