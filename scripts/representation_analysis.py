"""
Representation/latent-space analysis: PCA, t-SNE, UMAP projections of the Morgan-
fingerprint feature space, colored by (a) training (Dataset A) vs. the real external
literature holdout, to visually confirm whether holdout generalization failure
correlates with feature-space distance -- the diagnostic Li et al. 2023 (npj Comp.
Mater.) used for Materials Project 2018->2021 drift, applied here to this paper's
own cross-database polymer test.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

sys.path.insert(0, 'scripts')
from benchmark_models import load_fing

def main():
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    _, X_train = load_fing('data/datasetA_fing_recomputed.csv')

    holdout_df = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    _, X_holdout_all = load_fing('data/holdout_fing.csv')
    keep_mask = (holdout_df['DuplicateStatus'] != 'fully_duplicate').values
    holdout_df = holdout_df[keep_mask].reset_index(drop=True)
    X_holdout = X_holdout_all[keep_mask]

    # one row per UNIQUE polymer structure for a cleaner picture (duplicated rows
    # under different gases/conditions would otherwise swamp the plot with repeats)
    trainA_unique = trainA.drop_duplicates(subset='Smiles')
    X_train_unique = X_train[trainA_unique.index.values]

    X_all = np.vstack([X_train_unique, X_holdout])
    labels = np.array(['Dataset A (training)'] * len(X_train_unique) +
                       ['Literature holdout (novel)'] * len(X_holdout))
    dup_status = np.array(['train'] * len(X_train_unique) +
                           list(holdout_df['DuplicateStatus'].values))

    print(f'Projecting {X_all.shape[0]} unique structures '
          f'({len(X_train_unique)} train + {len(X_holdout)} holdout), {X_all.shape[1]} features')

    results = {}
    pca = PCA(n_components=2, random_state=0)
    results['PCA'] = pca.fit_transform(X_all)
    print('PCA explained variance ratio (PC1, PC2):', pca.explained_variance_ratio_)

    tsne = TSNE(n_components=2, random_state=0, perplexity=30, init='pca')
    results['tSNE'] = tsne.fit_transform(X_all)

    reducer = umap.UMAP(n_components=2, random_state=0)
    results['UMAP'] = reducer.fit_transform(X_all)

    fig = plt.figure(figsize=(13, 12))
    gs = fig.add_gridspec(2, 4)
    ax_pca = fig.add_subplot(gs[0, 0:2])
    ax_tsne = fig.add_subplot(gs[0, 2:4])
    ax_umap = fig.add_subplot(gs[1, 1:3])
    axes = [ax_pca, ax_tsne, ax_umap]
    for ax, (method, coords) in zip(axes, results.items()):
        for lab, color in [('Dataset A (training)', 'tab:blue'), ('Literature holdout (novel)', 'tab:red')]:
            m = labels == lab
            ax.scatter(coords[m, 0], coords[m, 1], s=16, alpha=0.5, label=lab, color=color)
        ax.set_title(method, fontsize=14)
        ax.set_xlabel(f'{method} 1', fontsize=12)
        ax.set_ylabel(f'{method} 2', fontsize=12)
        ax.tick_params(labelsize=11)
    axes[0].legend(markerscale=2, fontsize=11)
    plt.tight_layout()
    plt.savefig('figures/representation_train_vs_holdout.png', dpi=200)
    print('wrote figures/representation_train_vs_holdout.png')

    # quantitative overlap check: nearest-neighbor distance from each holdout point
    # to its nearest Dataset-A training point, in the original (un-reduced) fingerprint
    # space -- a cheap, defensible numeric companion to the qualitative UMAP picture
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=1, metric='jaccard')
    nn.fit(X_train_unique > 0)
    dists, _ = nn.kneighbors(X_holdout > 0)
    print('Nearest-neighbor Jaccard distance from holdout to nearest Dataset-A training point:')
    print('  median:', np.median(dists), 'mean:', np.mean(dists),
          'min:', np.min(dists), 'max:', np.max(dists))
    np.save('data/holdout_nn_distances.npy', dists)

    out = pd.DataFrame({
        'Name': holdout_df['Name'].values,
        'DuplicateStatus': holdout_df['DuplicateStatus'].values,
        'nn_jaccard_dist_to_trainA': dists.ravel(),
    })
    out.to_csv('data/holdout_nn_distances.csv', index=False)
    print('wrote data/holdout_nn_distances.csv')

if __name__ == '__main__':
    main()
