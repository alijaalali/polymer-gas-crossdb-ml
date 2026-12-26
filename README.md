# Cross-database generalization of machine-learning models for polymer gas-separation-membrane permeability

Data and analysis code for this project: machine-learned
models of polymer gas-separation permeability are benchmarked on a
literature-overlap-screened external holdout, not only on a random split
within one compiled database.

## Data (`data/`)

See `data/sources.md` for a full description of every file. In brief:

- `barnett_datasetA_imputed_all.csv` + the two `barnett_datasetAX_*.csv`
  files: the public training dataset (Yang et al., *Science Advances* 2022),
  used as released, with its own license in `data/barnett_repo_LICENSE`.
- `holdout_literature_extracted.csv` and
  `holdout_literature_extracted_with_dupstatus.csv`: the out-of-lineage
  literature holdout compiled for this study, with per-row source DOIs.
- `datasetA_*_recomputed.csv`, `holdout_desc.csv`, `holdout_fing.csv`:
  RDKit descriptor and Morgan-fingerprint features computed from the two
  datasets' own SMILES.
- Remaining files are intermediate or final results produced by the
  scripts below.

## Pipeline (`scripts/`)

Run in roughly this order (each script reads from and writes to `data/`):

1. `compute_datasetA_features.py`, `compute_holdout_features.py`,
   `parse_multicomp.py` -- feature computation, including composition-
   weighted feature averaging for blends/copolymers.
2. `check_leakage.py` -- canonical-SMILES overlap check between the
   holdout and Dataset A.
3. `benchmark_models.py`, `benchmark_models_desc.py` -- the main 18-model
   benchmark, fingerprint and descriptor features respectively.
4. `bootstrap_benchmark.py` -- source-level cluster bootstrap (2,000
   resamples) for 95% confidence intervals.
5. `representation_analysis.py`, `subgroup_and_error_analysis.py`,
   `shap_analysis.py`, `robustness_and_calibration.py`,
   `dnn_ensemble_and_multitask.py`, `pareto_timing.py`,
   `hyperparam_sensitivity.py`, `learning_curves.py`,
   `committee_and_diagnostics.py`, `training_data_cleaning.py`,
   `additional_validation_protocols.py` -- the full analysis suite
   (distribution-shift representation analysis, subgroup/failure-mode
   analysis, feature attribution, synthetic-noise robustness, uncertainty
   calibration, a literature-matched DNN-ensemble baseline and multi-task
   ablation, computational-cost/accuracy trade-off, hyperparameter
   sensitivity, learning curves, a committee-model baseline and an
   applicability-domain diagnostic, training-data influence cleaning, and
   three additional within-training-set validation protocols).
6. `make_figures.py`, `make_new_si_figures.py`, `make_schematic.py`,
   `make_shap_figure_wide.py`, `make_si_holdout_table.py` -- figure and
   table generation from the results produced above.
7. `cumulative_error_plot.py` -- empirical cumulative distribution of
   absolute error, gradient-boosting model, in-distribution vs. external
   holdout, all six gases.
8. `shap_interaction_heatmap.py` -- pairwise SHAP interaction-value
   heatmap, top-10 features, CO2, gradient-boosting model.
9. `multitask_bar_chart.py` -- single-task vs. multi-task MLP external-
   holdout R2 bar chart, complete-case subset, all six gases.
10. `full_benchmark_heatmap.py` -- external-holdout R2 heatmap, all 18
    model families x all 6 gases.
11. `sensitivity_novel_only.py` -- reruns the main benchmark restricted to
    holdout entries with no training-structure overlap at all, as a
    sensitivity check against the main benchmark's broader inclusion rule.
12. `training_data_cleaning_withinfold.py` -- redoes the training-data
    leverage/influence cleaning comparison with outlier flagging performed
    strictly inside each cross-validation fold's own training portion,
    to check whether the naive (global-flagging) comparison is optimistic.
13. `subgroup_by_polymer_type.py` -- re-evaluates each gas's best model
    separately on neat, blend/copolymer, and crosslinked/modified/
    carbonized holdout subsets, with no retraining.
14. `validation_redesign.py` -- prospective (Dataset-A-CV-selected) vs.
    retrospective (holdout-selected) model comparison, polymer-identity
    and chemical-cluster grouped cross-validation, publication-weighted
    holdout performance and leave-one-publication-out sensitivity, and a
    bootstrap resampling external holdout publications rather than
    training references.
15. `robeson_selectivity_analysis.py` -- predicted-vs-measured ideal gas
    selectivity for four gas pairs, using each gas's own best model, with
    a top-decile screening-hit-rate check.
16. `polyverse_second_holdout.py` -- evaluates each gas's already-identified
    best model on a second, independent external permeability dataset,
    screened for structural overlap against this project's own training
    and holdout data. The third-party data file itself
    (`master_transport_2025_08_13.csv`) is not included in this repository
    and must be downloaded separately from its own source,
    `github.com/Ramprasad-Group/polyVERSE`
    (`Other/Gas_permeability_solubility_diffusivity/`), under that
    repository's own license, and placed at
    `data/polyverse_master_transport.csv` before running this script.
17. `diffusivity_solubility_analysis.py` -- correlates computed TPSA against
    real experimental diffusivity and solubility data (same third-party
    source and placement as item 16) to test which physical term of the
    solution-diffusion relationship drives TPSA's feature-attribution
    dominance for whole-molecule permeability.
18. `graph_embedding_baseline.py` -- a nineteenth model family, a
    message-passing graph neural network in plain PyTorch operating
    directly on repeat-unit atomic connectivity, trained and evaluated
    under the same protocol as the eighteen base models.
19. `prospective_full_reanalysis.py` -- redoes the applicability-domain
    diagnostic, material-type stratification, both external-dataset
    evaluations, and the selectivity analysis using each gas's prospective
    (Dataset-A-CV-selected) model instead of the retrospective
    (best-holdout-score) model used everywhere else, as a parallel
    comparison. The prospective model per gas is read from
    `validation_redesign.py`'s own output rather than hardcoded.

## Software

Python 3.10; RDKit; scikit-learn; XGBoost; LightGBM; CatBoost; SHAP;
UMAP-learn; matplotlib; pandas; numpy. No commercial software was used.
Exact pinned package versions used to run this release's own scripts are
in `requirements.txt` (`pip install -r requirements.txt`). All scripts use
fixed random seeds (`random_state=0` throughout), so results are exactly
reproducible given the same pinned environment.
