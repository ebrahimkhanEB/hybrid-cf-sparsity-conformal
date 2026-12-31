# Where Blended Recommenders Fail: Sparsity-Aware Calibration and Group-Conditional Conformal Intervals for Hybrid Collaborative Filtering

Code and result files for the paper of the same title (MovieLens 100K).

The code builds three base recommenders (User-KNN, Item-KNN, SVD++), blends them (static, gated, affine-recalibrated, FWLS, gradient-boosting stacking) and evaluates conformal prediction intervals (global, Mondrian, overlap-group and adaptive) inside sparsity strata. It also contains the same-regime calibration check described in the paper.

## Repository contents

| Path | Content |
|---|---|
| `run_experiments.py` | Full pipeline: base models, blends, conformal intervals, same-regime check, tables and figures |
| `make_figures.py` | Draws Figures 1 and 2 of the paper from the CSV files in `results/` |
| `tune_hyperparameters.py` | Grid search used to choose the base-model hyperparameters |
| `grid_search_svdpp.csv` | SVD++ grid search: 1,200 configurations, 3-fold cross-validation RMSE and MAE |
| `grid_search_userknn.csv` | User-KNN grid search: 140 configurations, 3-fold cross-validation RMSE and MAE |
| `grid_search_itemknn.csv` | Item-KNN grid search: 140 configurations, 3-fold cross-validation RMSE and MAE |
| `results/` | Result tables (CSV) and figures (PNG) reported in the paper |
| `requirements.txt` | Library versions used for the reported results |

**Note on file names.** The tuning script saved its results under the names `svd_results_N_v2.csv` (a running snapshot written every 5 configurations), `item_cv_results1_v2` and `user_cv_results1_v2`. They are provided here as `grid_search_svdpp.csv` (the final snapshot, N = 1200), `grid_search_itemknn.csv` and `grid_search_userknn.csv`, converted to CSV with no other change. The main script does not read these files; the selected hyperparameters are set in the script.

**Note on the grid search.** The SVD++ search (1,200 configurations) was run in several sessions and resumed from checkpoints. An earlier version of `tune_hyperparameters.py` reset its record of the best configuration after each resume, so it could report the best of the configurations evaluated after the last restart instead of the best of all 1,200. The script in this repository restores the record from all saved results and checks it against the full list. The best configuration in `grid_search_svdpp.csv` is 80 factors, 60 epochs, learning rate 0.004, regularisation 0.1 (cross-validated RMSE 0.9299), and all results in the paper use it.

## Data

The MovieLens 100K data are not included. Download them from GroupLens:
https://grouplens.org/datasets/movielens/100k/

Unzip the archive so that the ratings file is at:

```
cg_data/ml-100k/u.data
```

relative to the folder containing the script. To use another location, set the environment variable `CG_BASE_DIR` to a folder that contains `ml-100k/u.data`. (`u.item` from the same archive is needed only by `tune_hyperparameters.py`.)

## Environment

Results in the paper were produced with Python 3.13.18 and the versions listed in `requirements.txt`
(NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.6.1, scikit-surprise 1.1.5).

```
pip install -r requirements.txt
```

## Running

```
python run_experiments.py
```

- Ten random 80/20 splits are used, with seeds 42 to 51 (`SEEDS` at the top of the script).
- Base-model hyperparameters are fixed in the script (`HP`). They are the configurations with the lowest 3-fold cross-validated RMSE in the grid searches in the CSV files above (training split of seed 42), and were reused for all seeds (SVD++: 80 factors, 60 epochs, learning rate 0.004, regularisation 0.1; User-KNN: k = 50, min k = 15; Item-KNN: k = 55, min k = 15). Rerunning the grid search is not needed.
- Trained base-model predictions are cached in `cg_data/checkpoints_cg/ml-100k/`. With an empty cache every seed is trained from scratch, which takes about 35 minutes per seed for the base models (roughly 6 hours or more for all ten seeds). To test the code quickly, set `SEEDS = [42]` in the script (the same-regime check then also runs for that seed only).
- Result tables and figures are written to `cg_data/checkpoints_cg/ml-100k/results/`.
- The script prints the library versions at the start of each run.
- The two figures in the paper are drawn from the result CSV files by `python make_figures.py results` (use the `results/` folder of this repository, or the folder that `run_experiments.py` writes to; needs `strata_rmse.csv`, `cp_coverage_by_item_alpha0.1.csv` and `cp_coverage_by_user_alpha0.1.csv`). They are written as `fig1_rmse_gain_by_stratum.png` and `fig2_conformal_coverage_by_stratum.png`.

## Reproducing the reported numbers without rerunning

The files in `results/` contain the numbers used in the paper's tables and figures (run with 80 SVD++ factors; the mean test RMSE of SVD++ in `per_seed_metrics.csv` is 0.9098), for example:

- `per_seed_metrics.csv`: test RMSE and MAE per seed and method
- `strata_rmse.csv`, `strata_bootstrap_ci.csv`: errors by sparsity stratum
- `cp_per_seed.csv`, `cp_overall_alpha0.1.csv`, `cp_worst_group_alpha0.1.csv`: conformal coverage and width
- `ablation.csv`: ablation results
- `same_regime_diagnostics.csv`, `same_regime_coverage.csv`, `same_regime_minus_oof.csv`: same-regime calibration check

`summary_mean_std.csv` and `summary_table.tex` also list the additional variant `Cell-Cov Hybrid (B)`, which is computed by the script but is not discussed in the paper.

## Citation

If you use this code, please cite the paper (reference to be added after publication) and the archived version of this repository:

DOI: https://doi.org/ZENODO-DOI-HERE

## License

MIT License (see `LICENSE`). The MovieLens data are subject to the GroupLens terms of use.