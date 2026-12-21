# SkinScreen: Multimodal Skin Lesion Classification on PAD-UFES-20

Six-class skin lesion classification from smartphone photos and patient questionnaires, with clustering, neural and neuro-fuzzy classifiers, and metaheuristic hyperparameter optimisation of RBF and LVQ networks.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BelalOsaKa/skinscreen-data-science-project/blob/main/notebooks/SkinScreen_Complete.ipynb)

**Paper:** [IEEE-format paper (PDF)](docs/phase2/SkinScreen_Phase2_IEEE_Paper.pdf) · Published version: _link to be added_

## Team

| Name | Student ID |
|---|---|
| Belal Salah | 320230057 |
| Nouran Ahmed Ahmed Ali Elshikh | 320230066 |

**Course:** AID427 New Trends in Data Science, Egypt-Japan University of Science and Technology (E-JUST), Section AID2.

## Dataset

[PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1) (DOI 10.17632/zr7vgbcyr2.1): 2,298 smartphone images of 1,641 lesions from 1,373 patients, each with a 21-field clinical questionnaire. Six diagnoses: BCC 845, ACK 730, NEV 244, SEK 235, SCC 192, MEL 52 (BCC, SCC and MEL are cancers).

The data are **not** included in this repository. Download the archive from Mendeley Data and extract it to `data/pad-ufes-20/` (`metadata.csv` plus an `images/` folder); see [data/README.md](data/README.md). The 76 hand-crafted image features are cached in `outputs/cache/image_features.csv`, so the code also runs with only `metadata.csv`.

## Pipeline

1. **Preprocessing:** leakage column (`biopsed`) and IDs dropped; patient-level 80/20 split (1,838 train / 460 test images, no shared patient) with `StratifiedGroupKFold`; imputation, missing-value indicators, winsorisation and scaling fitted inside each training fold; 153 features (77 clinical + 76 image).
2. **Dimensionality reduction:** PCA, LDA, SVD; Kernel PCA, SNE, t-SNE, UMAP, metric and non-metric MDS, Isomap, LLE.
3. **Feature selection:** filter, wrapper and embedded methods, plus a genetic algorithm, binary PSO and simulated annealing; the GA subset (56 features) is used by all Phase 2 models.
4. **Clustering:** hierarchical (Ward, complete, average, single), K-means, fuzzy c-means with a dimension-aware fuzzifier, a 12×12 self-organising map, and DBSCAN, each in the original, PCA and UMAP spaces.
5. **Six classifiers:** MLP feedforward, Elman and Jordan feedback MLPs, RBF network, LVQ (LVQ1 / LVQ2.1) and ANFIS, compared with a classical scikit-learn MLP and the Phase 1 logistic regression.
6. **HPO experiment:** RBF and LVQ tuned with four optimisers (genetic algorithm, particle swarm optimisation, grey wolf optimiser, differential evolution) and random search, each with 100 evaluations, three seeds and a fitness of inner 3-fold patient-grouped CV balanced accuracy.
7. **Evaluation:** 5-fold patient-grouped CV and the 20 % hold-out with accuracy, error rate, precision, recall, F1, specificity, MCC, ROC-AUC and cancer sensitivity/specificity; confusion matrices, over/under-fitting diagnosis, Friedman and Wilcoxon tests, comparison with published work.

## Main results

Balanced accuracy is the main metric because the classes are imbalanced (BCC : MEL = 16 : 1). Sorted by 5-fold CV balanced accuracy (`outputs/tables/eval_kfold_cv_phase2.csv`, `eval_holdout_all_metrics_phase2.csv`):

| Model | 5-fold CV balanced acc. | Test acc. | Test balanced acc. | Test macro-F1 | Test ROC-AUC | Cancer sensitivity |
|---|---|---|---|---|---|---|
| Logistic Regression (Phase 1 best) | 0.713 ± 0.015 | 0.676 | 0.684 | 0.638 | 0.918 | 0.927 |
| Feedback MLP: Elman | 0.695 ± 0.017 | 0.639 | 0.667 | 0.614 | 0.915 | 0.927 |
| Feedback MLP: Jordan | 0.692 ± 0.013 | 0.670 | 0.680 | 0.637 | 0.919 | 0.922 |
| RBF (PSO-tuned) | 0.689 ± 0.009 | 0.626 | 0.684 | 0.592 | 0.906 | 0.931 |
| MLP feedforward (PyTorch) | 0.684 ± 0.019 | 0.659 | 0.682 | 0.623 | 0.919 | 0.927 |
| RBF (GA-tuned) | 0.682 ± 0.014 | 0.613 | 0.669 | 0.568 | 0.901 | 0.927 |
| RBF (DE-tuned) | 0.680 ± 0.007 | 0.637 | 0.668 | 0.584 | 0.907 | 0.945 |
| RBF (random search-tuned) | 0.679 ± 0.016 | 0.613 | 0.648 | 0.564 | 0.905 | 0.922 |
| RBF (GWO-tuned) | 0.670 ± 0.013 | 0.633 | 0.654 | 0.589 | 0.904 | 0.917 |
| ANFIS | 0.663 ± 0.032 | 0.656 | 0.664 | 0.618 | 0.906 | 0.959 |
| LVQ (PSO-tuned) | 0.629 ± 0.015 | 0.589 | 0.597 | 0.513 | 0.859 | 0.940 |
| LVQ (GWO-tuned) | 0.621 ± 0.034 | 0.567 | 0.602 | 0.545 | 0.849 | 0.959 |
| LVQ (random search-tuned) | 0.619 ± 0.039 | 0.559 | 0.594 | 0.526 | 0.846 | 0.899 |
| LVQ (DE-tuned) | 0.618 ± 0.025 | 0.591 | 0.600 | 0.523 | 0.854 | 0.945 |
| LVQ (GA-tuned) | 0.593 ± 0.014 | 0.520 | 0.614 | 0.502 | 0.852 | 0.931 |
| MLP classical (scikit-learn) | 0.542 ± 0.032 | 0.737 | 0.556 | 0.561 | 0.912 | 0.908 |
| RBF (default settings) | 0.499 ± 0.029 | 0.478 | 0.475 | 0.417 | 0.792 | 0.826 |
| LVQ (default settings) | 0.458 ± 0.023 | 0.630 | 0.445 | 0.456 | 0.798 | 0.835 |

Key findings:

- **Tuning matters.** Every optimiser improves RBF by 0.171–0.190 and LVQ by 0.136–0.171 CV balanced accuracy over the default settings, on 5 of 5 folds (one-sided Wilcoxon p = 0.031; `p2_eval_wilcoxon_vs_default.csv`).
- **The optimiser matters little.** Inner-CV fitness after 100 evaluations: RBF 0.692 (random search) to 0.702 (GWO); LVQ 0.606 (random search) to 0.620 (GWO). On the held-out patients, mean over three seeds, random search gives the best LVQ (0.590) and ties GWO for RBF (0.656 vs 0.656); PSO gives the best RBF (0.679) (`p2_hpo_summary.csv`, `p2_hpo_test_robustness.csv`).
- **Tuned RBF matches the MLPs.** The PSO-tuned RBF reaches 0.684 test balanced accuracy, the same as logistic regression; Elman and Jordan feedback gives no consistent gain over the feedforward MLP.
- **Clustering follows the space, not the algorithm.** In the original 153-D space ARI is at most 0.093; on UMAP it rises to 0.178–0.267, with DBSCAN finding two clusters (`p2_clu_summary.csv`).
- **Missing-data shortcut.** All 804 blank questionnaires are non-cancer. On complete-questionnaire records only, logistic regression drops from 0.720 to 0.592 (clinical) and from 0.706 to 0.560 (fusion) test balanced accuracy (`rob_full_vs_complete_metadata.csv`).

### Figures

| HPO convergence (RBF and LVQ) | Mean rank of all models across CV folds |
|---|---|
| ![HPO convergence](outputs/figures/p2_hpo_01_convergence.png) | ![Mean ranks](outputs/figures/p2_eval_02_mean_ranks.png) |
| **Clusters before and after reduction** | **Per-class test recall** |
| ![Clustering before and after reduction](outputs/figures/p2_clu_08_before_after_grid.png) | ![Per-class recall](outputs/figures/p2_eval_01_per_class_recall.png) |

## How to run

### Google Colab

Click the **Open in Colab** badge above. The first cell clones this repository and installs `requirements.txt`. Then upload the PAD-UFES-20 archive (or at least `metadata.csv`) to `data/pad-ufes-20/` inside the cloned folder and choose **Runtime → Run all**. Without the images, the cached image features in `outputs/cache/` are used.

### Locally

```bash
git clone https://github.com/BelalOsaKa/skinscreen-data-science-project.git
cd skinscreen-data-science-project
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put PAD-UFES-20 in data/pad-ufes-20/ (see data/README.md)

jupyter notebook notebooks/SkinScreen_Complete.ipynb   # Phase 1 + Phase 2, all results
python scripts/run_pipeline.py                         # Phase 1 pipeline as a script (--fast for a quick run)
python scripts/robustness_check.py                     # missing-data shortcut check
```

Useful options of `run_pipeline.py`: `--data-dir PATH`, `--output-dir PATH`, `--no-images`, `--smote`, `--cnn`, `--skip eda reduction clustering selection`. All results are written to `outputs/figures/` and `outputs/tables/`. Every random step uses fixed seeds; no GPU is needed.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   └── SkinScreen_Complete.ipynb   Phase 1 + Phase 2, with outputs
├── src/                            preprocessing, features, reduction, clustering,
│                                   feature selection, models, evaluation, report
├── scripts/
│   ├── run_pipeline.py             Phase 1 pipeline from the command line
│   └── robustness_check.py         missing-data shortcut analysis
├── outputs/
│   ├── figures/                    all figures (p2_* = Phase 2)
│   ├── tables/                     all result tables (CSV)
│   └── cache/image_features.csv    cached image features
├── data/
│   └── README.md                   how to download PAD-UFES-20
└── docs/
    ├── phase1/                     cover sheet, report, IEEE paper
    └── phase2/                     cover sheet, IEEE paper, documentation, slides, video
```
