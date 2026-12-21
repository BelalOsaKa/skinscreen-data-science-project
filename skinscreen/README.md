# SkinScreen — AID427 Project (Phase 1 + Phase 2)

Team: Nouran Ahmed (320230066), Belal Salah (320230057) — AID2

Multimodal skin-lesion classification on **PAD-UFES-20** (smartphone images + patient clinical data),
6 classes: ACK, BCC, MEL, NEV, SCC, SEK (plus a cancer vs non-cancer referral view).

## Quick start

```bash
pip install -r requirements.txt
# 1. download PAD-UFES-20 and extract it into data/pad-ufes-20/  (see data/README.md)
# 2. run everything (EDA -> reduction -> clustering -> selection -> models -> report)
python run_pipeline.py            # full run
python run_pipeline.py --fast     # quick check (smaller searches)
```

Options: `--data-dir PATH`, `--output-dir PATH`, `--smote` (SMOTE inside training folds),
`--cnn` (add ResNet-50 embeddings, needs torch/torchvision), `--skip eda reduction clustering selection`.

Results: `outputs/figures/*.png`, `outputs/tables/*.csv`, and a summary with interpretation in
`outputs/REPORT.md`. Image features are cached in `outputs/cache/`, so later runs skip extraction.

## How the code covers the Phase 1 cover sheet

| Cover-sheet item | Where | Main outputs |
|---|---|---|
| Problem introduction / dataset description | this README, `src/config.py`, `src/data_loading.py` | `eda_overview.csv` |
| Data analysis & preprocessing | `src/eda.py`, `src/preprocessing.py`, `src/image_features.py` | `eda_01…09_*.png` |
| Visualisation before/after reduction & clustering | `src/reduction.py`, `src/clustering.py` | `red_03/04_*.png`, `clu_02_*.png` |
| Linear reduction: PCA, LDA, SVD | `reduction.linear_reduction` | `red_01…03`, `red_linear_summary.csv` |
| Non-linear: Kernel PCA, SNE, t-SNE, UMAP, metric & non-metric MDS, Isomap, LLE | `reduction.nonlinear_reduction` (SNE is implemented from scratch) | `red_04_*`, `red_06_sne_convergence.png`, `red_nonlinear_quality.csv` |
| Reduction as preprocessing | `reduction.downstream_comparison` | `red_05_*`, `red_downstream_comparison.csv` |
| Clustering before vs after reduction | `clustering.run_clustering` (KMeans, Ward, GMM; silhouette, DB, CH, ARI, NMI, purity) | `clu_01…04`, `clu_metrics_before_after.csv` |
| Feature selection: filter | `feature_selection.filter_methods` (variance, correlation, ANOVA-F, MI, χ²) | `fs_01_*` |
| Feature selection: wrapper | `feature_selection.wrapper_methods` (SFS forward, SFS backward, RFE, RFECV) | `fs_02_rfecv.png` |
| Feature selection: embedded | `feature_selection.embedded_methods` (L1, L2, Elastic Net, RF importance) | `fs_03_embedded.png` |
| Feature selection: GA & metaheuristics | `feature_selection.genetic_algorithm`, `binary_pso`, `simulated_annealing` (from scratch) | `fs_04_*_convergence.png`, `fs_comparison.csv` |
| Model implementations | `src/models.py` (LogReg, LDA, NB, KNN, DT, RF, ExtraTrees, HistGB, SVM, MLP, XGBoost) | |
| 80/20 split + all metrics | `evaluation.evaluate_models` (patient-level split) | `eval_holdout_all_metrics.csv` |
| k-fold CV + average accuracy | same (5-fold, patient-grouped) | `eval_kfold_cv.csv`, `eval_05_cv_folds.png` |
| Confusion matrix, accuracy, error rate, precision, recall, F1, ROC-AUC | `evaluation.compute_metrics`, `plot_confusion`, `plot_roc` | `eval_01…03` |
| Over/underfitting interpretation & comparisons | `evaluation.diagnose_fit`, learning curve, modality comparison | `eval_04`, `eval_06`, `eval_07` |
| Comparison with related work (table) | `src/report.py` | `related_work_comparison.csv` |

## Design decisions (worth mentioning in the report)

- **No leakage:** the `biopsed` column and the IDs are dropped. The 80/20 split and every CV are
  **patient-level** (`StratifiedGroupKFold`), because one patient can have several photos.
  Imputers, scalers and SMOTE are fitted inside each training fold. Feature selection uses
  only the training set, and the final subset is chosen by inner-CV score, never by test score.
- **Missing data:** `UNK` and blank answers count as missing. Numeric values are median-imputed,
  categorical ones get their own `MISSING` level, binary ones use the mode, and every incomplete
  column gets an explicit `<col>_missing` indicator.
- **Noise:** numeric outliers are winsorised (3×IQR). Images are colour-normalised
  (Shades-of-Gray), median-filtered and resized to 128×128. Image-quality statistics (resolution,
  brightness, sharpness) appear in the EDA only and are **not** model features, so the model
  cannot learn which phone took the photo.
- **Imbalance (16:1):** class weights (or balanced sample weights for XGBoost), optional SMOTE,
  and balanced accuracy / macro-F1 as the main metrics.
- **Image features:** colour moments in RGB/HSV/Lab, HSV histograms, GLCM texture, LBP, and
  Otsu-segmented lesion shape and colour contrast (76 features). `--cnn` adds ResNet-50 embeddings.

## Robustness check (missing-data shortcut)

All 804 images whose patient questionnaire is blank are **non-cancer** (ACK, NEV, SEK), so the
missingness pattern itself predicts "not cancer". `robustness_check.py` measures how much of the
score comes from that by re-running clinical-only, image-only and fused models on the 1,494
images with a complete questionnaire:

```bash
python robustness_check.py          # after run_pipeline.py; writes rob_* figures and tables
```

Logistic Regression, test balanced accuracy: clinical 0.720 → 0.592, image 0.416 → 0.326,
fusion 0.706 → 0.560 (full data → complete records only).

## Running without the image files

The hand-crafted image features are cached in `outputs/cache/image_features.csv`, so the whole
pipeline also runs with only `metadata.csv` in `data/pad-ufes-20/`:

```bash
python run_pipeline.py --no-images
```

Only the sample-image figure (`eda_09`) is skipped. A full run took about 28 minutes on a laptop;
non-metric MDS and the metaheuristic feature selection are the slowest steps.

## Notes

- The related-work numbers in `src/report.py` were checked against each paper (November 2026).
- The metaheuristics are stochastic: Simulated Annealing can return a slightly different subset
  on another machine. The GA subset, the chosen model and every model metric reproduce exactly.

## Phase 2 (clustering, neural models, metaheuristic HPO)

Phase 2 lives in **`SkinScreen_Complete.ipynb`** (Sections 10–15). It reuses the Phase 1 pipeline
(same patient-level split, same 56 GA-selected features) and writes its results to
`outputs_complete/figures/p2_*.png` and `outputs_complete/tables/p2_*.csv`.

| Cover-sheet item | Notebook section | Main outputs |
|---|---|---|
| Clustering: HAC (Ward/complete/average/single), K-means, fuzzy c-means (own, dimension-aware fuzzifier m*), SOM 12×12 (own), DBSCAN (k-distance knee) | 10 | `p2_clu_01…10`, `p2_clu_summary.csv` |
| Non-linear reduction (Kernel PCA, SNE, t-SNE, UMAP, MDS, Isomap, LLE) and clustering before/after reduction | 5, 10.6 | `red_04_*`, `p2_clu_08_before_after_grid.png` |
| MLP feedforward (PyTorch) and feedback (Elman, Jordan) vs classical MLP | 11, 13.1 | `p2_nn_01`, `p2_nn_02`, `p2_nn_cost.csv` |
| RBF network (own: K-means centres, RMS widths, class-weighted ridge read-out) | 11.2 | `p2_nn_04` |
| LVQ1 / LVQ2.1 (own, optional class-balanced sampling) | 11.3 | `p2_nn_04` |
| ANFIS (first-order Takagi–Sugeno, LDA-5 inputs, 12 FCM rules, PyTorch) | 11.4 | `p2_nn_03` |
| RBF and LVQ tuned with GA, PSO, GWO, DE vs random search (100 evaluations, 3 seeds, inner 3-fold patient-grouped CV) | 12 | `p2_hpo_01…03`, `p2_hpo_*.csv` |
| 80/20 hold-out with all metrics, 5-fold CV, confusion matrices, ROC-AUC, over/under-fitting, Friedman + Wilcoxon | 13 | `eval_*_phase2`, `p2_eval_01…02`, `p2_eval_wilcoxon_vs_default.csv` |
| Comparison with other studies | 14 | `p2_related_work_comparison.csv` |

Main findings: tuning raises CV balanced accuracy from 0.499 to 0.670–0.689 (RBF) and from 0.458 to
0.593–0.629 (LVQ), Wilcoxon p = 0.031 for every optimiser; the metaheuristics are not reliably better
than random search on unseen patients; the PSO-tuned RBF (test BACC 0.684, AUC 0.906) matches the
PyTorch MLPs and trains about 10× faster; logistic regression (CV 0.713) stays the best model.

Run: open the notebook and run all cells (CPU only; PyTorch, UMAP and scikit-learn needed).
`phase2_code.py` in the submission archive is a plain-Python export of the notebook’s code cells.
