# Notebooks

All notebooks are in the repository root. This directory contains this guide only.

The notebooks follow a lab-notebook structure: each is a self-contained hypothesis-driven experiment. Run them in order for a coherent narrative; or run any individual notebook independently (they all load data from `HW3Data/`).

---

## Notebook Inventory

### 1. `RF Attempt.ipynb` — Baseline Random Forest

**Purpose:** Establish a baseline classifier and perform initial feature importance analysis.

| Section | Description |
|---------|-------------|
| Data loading & label encoding | Load train/test CSVs; label-encode all categoricals including `subject` |
| RF training | `n_estimators=1000`, `max_depth=6`, `class_weight='balanced'` |
| Training AUC | 0.9304 (significant overfitting vs. Kaggle score) |
| Feature importance | Top feature: `subject` (0.0429 Gini importance) — identified as a distribution-shift trap |
| Submission | Generates `submission_20251013_153126.csv`; Kaggle AUC: **0.592** |

**Key output:** `feature_importance.png`, `image.png`

---

### 2. `PCA.ipynb` — Exploratory Data Analysis and Dimensionality Reduction

**Purpose:** Understand the `subject` distribution shift between train and test sets; visualize class structure.

| Section | Description |
|---------|-------------|
| Subject distribution analysis | Identifies 2 unseen subjects (E, J) in test; quantifies affected rows (54.3%) |
| PCA — training set | 2-component projection; 73.32% variance explained; subject clusters visible |
| PCA — test set | Subject E projects perpendicular to all training clusters |
| PCA by output label | Class boundary structure in 2D space |
| Train vs. test overlay | Confirms distribution shift; motivates encoding-based imputation |

**Key output:** `image-1.png`, `image-2.png`, `image-3.png`

---

### 3. `ProbeFeatures.ipynb` — Feature Selection with Probe Variables (Boruta-style) and ElasticNet

**Purpose:** Use injected noise features (probes) for unsupervised feature selection; fit an ElasticNet classifier on the reduced feature set.

| Section | Description |
|---------|-------------|
| Probe injection | 28 probe features injected (various cardinalities); total shape 4584 × 700 |
| Feature selection | Features weaker than the strongest probe are dropped; 184 features eliminated |
| ElasticNet with CV | Grid search over C and l1_ratio; best CV AUC: 0.698 |
| Submission | Generates `submission_elasticnet_20251014_160541.csv`; Kaggle AUC: **0.549** |

**Key finding:** Despite removing 184 features, ElasticNet underperforms the RF baseline. The linear model is insufficient for this dataset's structure.

---

### 4. `encoding+RF+Tuning.ipynb` — Hybrid Categorical Encoding with RF and Hyperparameter Tuning

**Purpose:** Directly solve the unseen-subject problem with encoding strategies; tune the best approach.

| Section | Description |
|---------|-------------|
| Subject analysis | 54.3% of test rows have unseen subjects; per-subject positive rates documented |
| Solution 1: Drop subject | CV AUC: 0.729 (baseline without subject) |
| Solution 2: Target encoding | Smoothed mean encoding; CV AUC: 0.804 |
| Solution 3: Frequency encoding | Count-based; CV AUC: 0.757 |
| Solution 4: Hybrid (both) | Target + frequency concatenated; CV AUC: 0.810 |
| Smoothing parameter tuning | Optimal smoothing = 100 |
| RF hyperparameter tuning | RandomizedSearchCV, 50 candidates, 5-fold CV; best CV AUC: **0.855** |
| Submission | Generates `submission_hybrid_tuned_20251014_221120.csv`; Kaggle AUC: **0.718** |

**Key outputs:** `image-4.png`, `image-5.png`, `image-6.png`

---

### 5. `xgboosthw3.ipynb` — XGBoost Baseline (No Encoding)

**Purpose:** Establish a baseline XGBoost performance without the hybrid encoding, for controlled comparison.

| Section | Description |
|---------|-------------|
| Data loading | Via Google Colab / Google Drive mount |
| Label encoding | Standard label encoding for `subject` and other categoricals |
| XGBoost CV | `scale_pos_weight=0.18` for class imbalance; CV AUC: **0.761** |
| Submission | Generates `xgb_submission_20251016_005405.csv`; Kaggle AUC: **0.596** |

**Key finding:** XGBoost without encoding marginally outperforms RF baseline, confirming model architecture alone is insufficient — encoding is the key lever.

---

### 6. `xgboost_hybrid_bayesian.ipynb` — Final Model: XGBoost + Hybrid Encoding + Bayesian Optimization

**Purpose:** Combine the best encoding strategy (hybrid) with the best model architecture (XGBoost) and Bayesian hyperparameter search (Optuna). This is the final submitted model.

| Section | Description |
|---------|-------------|
| Step 1: Load data | Training: 4584 × 670; Test: 1732 × 669 |
| Step 2: Encoding functions | Target encoding + frequency encoding (modular functions) |
| Step 3: Hybrid encoding | Final shape: 4584 × 674 (672 features + 2 encoded subject cols) |
| Step 4: Baseline XGBoost | `scale_pos_weight=0.18`; CV AUC: 0.853 |
| Step 5: Bayesian optimization | 60 Optuna trials, 5-fold StratifiedKFold; best CV AUC: **0.859** |
| Step 6: Optimization history | `optuna_optimization.png` |
| Step 7: Train final model | Best Optuna params applied to full training set |
| Step 8: Baseline vs. optimized | Comparison chart saved as `xgboost_comparison.png` |
| Step 9: Feature importance | Gain-based XGBoost importance; `xgboost_feature_importance.png` |
| Step 9.5: SHAP values | Global SHAP bar + beeswarm plots; `shap_bar_plot.png`, `shap_summary_plot.png` |
| Step 10: Generate submission | `submission_xgboost_hybrid_bayesian_20251017_114724.csv`; Kaggle AUC: **0.731** |

**Key outputs:** `optuna_optimization.png`, `xgboost_comparison.png`, `xgboost_feature_importance.png`, `shap_bar_plot.png`, `shap_summary_plot.png`, `image-7.png`, `image-8.png`

---

### 7. `SingleFileSubmission.ipynb` — Consolidated End-to-End Pipeline

**Purpose:** Self-contained single-file version of the full pipeline (data load → encoding → model → submission), suitable for reproduction without running the individual experiment notebooks.

| Section | Description |
|---------|-------------|
| Experiment 1 | RF baseline with label encoding |
| Full pipeline | Encoding + XGBoost + submission generation |

---

## How to Run

### Prerequisites

```bash
git clone https://github.com/reidsendroff/interpretable-tabular-classification.git
cd interpretable-tabular-classification
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Obtain `train_data.csv` from the course portal and place it at `HW3Data/train_data.csv`. See `data/DATA_SOURCES.md` for details.

### Launch

```bash
jupyter lab
```

Open notebooks in order (1–6) or jump directly to `xgboost_hybrid_bayesian.ipynb` for the final model.

---

## Key Outputs

| Artifact | Generated By | Description |
|----------|-------------|-------------|
| `feature_importance.png` | `RF Attempt.ipynb` | RF Gini feature importance bar chart |
| `shap_bar_plot.png` | `xgboost_hybrid_bayesian.ipynb` | SHAP global feature importance |
| `shap_summary_plot.png` | `xgboost_hybrid_bayesian.ipynb` | SHAP beeswarm (directional impact) |
| `optuna_optimization.png` | `xgboost_hybrid_bayesian.ipynb` | Bayesian search convergence curve |
| `submission_xgboost_hybrid_bayesian_20251017_114724.csv` | `xgboost_hybrid_bayesian.ipynb` | Final Kaggle submission (0.731 AUC) |

---

## Notebook Improvements (Future Work)

- [ ] Standardize all notebooks to use a shared `utils.py` for encoding functions (currently duplicated between notebooks 4 and 6)
- [ ] Add cross-notebook experiment tracking (e.g., MLflow or a results CSV)
- [ ] Replace Google Drive mount in `xgboosthw3.ipynb` with local path for reproducibility
- [ ] Add LIME explanations for individual prediction instances
- [ ] Parameterize data paths via environment variables or a config file
- [ ] Add test for data shape at notebook startup to catch path issues early
