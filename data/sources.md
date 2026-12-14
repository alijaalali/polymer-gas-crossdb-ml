# Data sources

- `barnett_datasetA_imputed_all.csv`, `barnett_datasetAX_desc.csv`,
  `barnett_datasetAX_fing.csv`: companion data to Yang et al., *Science
  Advances* 8, eabn9545 (2022), https://doi.org/10.1126/sciadv.abn9545,
  downloaded from https://github.com/jsunn-y/PolymerGasMembraneML (MIT
  license, see `barnett_repo_LICENSE` and `barnett_repo_README.md`). 778
  rows, 202 unique literature references, years 1946-2018, six gases (He,
  H2, O2, N2, CO2, CH4), raw values plus two imputation variants (Bayesian
  linear regression, extra trees) per the method of Yuan et al., *J.
  Membr. Sci.* 627, 119207 (2021), https://doi.org/10.1016/j.memsci.2021.119207.

- `datasetA_desc_recomputed.csv`, `datasetA_fing_recomputed.csv`: RDKit
  descriptor and Morgan-fingerprint features recomputed independently from
  the dataset's own SMILES column (not the original repository's
  precomputed feature files, which cover unique structures only, not the
  full row set).

- `holdout_literature_extracted.csv`, `holdout_literature_extracted_with_dupstatus.csv`:
  the out-of-lineage literature holdout compiled for this study (194 rows,
  one row per reported measurement), with the latter file's final column
  marking rows found to be exact or partial re-measurements of Dataset A
  compounds. Each row's `Reference` column is the source publication's DOI.

- `holdout_desc.csv`, `holdout_fing.csv`: RDKit descriptor and
  Morgan-fingerprint features computed from the holdout set's own SMILES.

- `dataset_A_reference_list.txt`: the 202 unique literature references in
  Dataset A, used for the literature-overlap screen described in
  `sources.md` and implemented in the pipeline scripts.

- Datasets B, C, and D from the Barnett/Yang repository (hypothetical
  polymer SMILES for virtual screening, no measured permeability labels)
  are not included here, since they are not used in this work.

- All other files in this directory are intermediate or final results
  (benchmark scores, bootstrap confidence intervals, SHAP values, learning
  curves, calibration results, etc.) produced by the scripts in
  `../scripts` from the data files above.
