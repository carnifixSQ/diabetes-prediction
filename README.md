# Diabetes Screening — Pima Indians Dataset

A leakage-free ML screening pipeline tuned for high sensitivity.

Evaluated across four model families using repeated stratified cross-validation (25 runs per model), a regularized Logistic Regression pipeline with an optimized probability threshold (0.225) outperformed more complex tree ensembles on parsimony while matching their discrimination (0.8419 vs. 0.8421 CV ROC-AUC).

On the held-out test set, it catches **88.9% (48/54)** of positive cases at a **0.820 ROC-AUC**.

> **Disclaimer:** Educational and research artifact only. Not a clinical diagnostic tool and requires external validation before any medical use.

**[Quick start](#quick-start) · [The idea](#the-idea) · [Preprocessing](#dataset--preprocessing) · [Results](#results) · [Threshold tuning](#threshold-tuning) · [Artifacts](#artifacts--next-steps)**

## Quick start

Clone the repository and run the training and evaluation pipeline:

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

pip install -r requirements.txt
python train.py
```

The script:

1. Outputs cross-validation metrics.
2. Optimizes the decision threshold using out-of-fold predictions.
3. Evaluates the final pipeline on the held-out test split.
4. Serializes the resulting artifacts to disk.

## The idea

In medical screening, **false negatives** carry a significantly higher cost than false positives. Missing an early-stage case delays intervention, whereas a false alarm triggers a confirmatory test.

Standard classification defaults optimize for accuracy at a **0.50** threshold, which can under-detect positive cases in imbalanced clinical cohorts.

Rather than relying on black-box ensembles for marginal gains, this pipeline enforces two design rules:

- **Strict simplicity:** Select the simplest model within 0.005 ROC-AUC of the best performer.
- **Out-of-fold threshold calibration:** Decouple probability estimation from the final decision threshold.

### Design decisions

| Decision | Standard baseline | This pipeline |
|---|---|---|
| Zero-value handling | Drop rows or impute blindly | Domain-aware NaN masking + missingness indicators |
| Model selection | Pick highest raw CV score | Parsimony rule (`AUC_TOL = 0.005`) |
| Decision boundary | Default 0.50 threshold | Calibrated on pooled OOF predictions for ≥ 0.85 target recall |
| Leakage control | Global scaling/imputation | All transforms fit strictly inside CV training folds |

## Dataset & Preprocessing

The pipeline uses the **Pima Indians Diabetes Database**:

- 768 female patients aged 21+
- 8 clinical features
- 34.9% positive class rate
- Stratified 80/20 train-test split
- 614 training samples / 154 test samples
- 54 positive cases in the test set
- `random_state=42`

### 1. Physiological zero masking

Zero entries in the following features are biologically invalid and are converted to `NaN` before preprocessing:

- Glucose
- BloodPressure
- SkinThickness
- Insulin (~49% missing)
- BMI (~30% missing)

### 2. Skew & outlier retention

High Insulin values (original skewness: **2.17**) represent genuine metabolic extremes rather than sensor errors and are retained.

For linear models, the following features undergo a `log(1 + x)` transformation:

- Insulin
- DiabetesPedigreeFunction
- Age

This reduces insulin skewness to **-0.09**.

### 3. Imputation & scaling

- `SimpleImputer(strategy="median", add_indicator=True)` preserves missingness patterns as binary features.
- Linear models apply `StandardScaler`.
- Tree models consume unscaled or native missing values directly.

All preprocessing steps are fitted within the cross-validation training folds to prevent data leakage.

## Results

Candidate models were benchmarked on the training split using **5×5 Repeated Stratified K-Fold Cross-Validation (25 fits per model)**.

### Model configurations

| Model | Configuration |
|---|---|
| Logistic Regression | `C=1.0`, `max_iter=2000` |
| Random Forest | 300 trees, `min_samples_leaf=5`, `max_features="sqrt"` |
| HistGradientBoosting | `max_depth=3`, `learning_rate=0.05`, `max_iter=100` |
| Soft Voting Ensemble | Unweighted probability average of the three classifiers |

### Cross-validation performance

| Model | CV ROC-AUC | Std | Average Precision | Selected |
|---|---|---|---|---|
| **Logistic Regression** | 0.8419 | 0.0069 | 0.7232 | **Yes** |
| Soft Voting Ensemble | 0.8421 | 0.0039 | 0.7190 | No (within 0.005 tol) |
| Random Forest | 0.8360 | 0.0031 | 0.7099 | No |
| HistGradientBoosting | 0.8270 | 0.0056 | 0.7045 | No |

Logistic Regression was selected because its ROC-AUC was within the predefined tolerance of the best-performing model while offering a simpler and more interpretable architecture.

### Held-out test performance

The final pipeline was fitted on the full training set and evaluated **once** on the unseen test split (154 samples).

**Selected probability threshold: 0.225**

| Metric | Value | 95% Wilson CI |
|---|---|---|
| ROC-AUC | 0.820 | — |
| Recall (Sensitivity) | **0.889** | [0.78, 0.95] |
| Specificity | 0.630 | [0.53, 0.72] |
| Precision (PPV) | 0.565 | — |
| F1-score | 0.691 | — |
| Accuracy | 0.721 | — |

### Confusion matrix

| | Predicted Positive | Predicted Negative |
|---|---|---|
| **Actual Positive** | 48 (TP) | 6 (FN) |
| **Actual Negative** | 37 (FP) | 63 (TN) |

Lowering the threshold from **0.50** to **0.225** reduced false negatives on the test set from **9 to 6**.

This corresponds to approximately **two additional false positives** per avoided missed case.

## Threshold tuning

To prevent test-set leakage, the operating threshold was selected **exclusively from pooled out-of-fold (OOF) training probabilities**.

The procedure finds the **maximum** threshold satisfying a predefined **target sensitivity constraint**.

### Threshold comparison

| Target Recall | Threshold | OOF Recall | OOF Specificity | OOF Precision |
|---|---|---|---|---|
| 0.950 | 0.137 | 0.950 | 0.472 | 0.491 |
| 0.900 | 0.188 | 0.900 | 0.562 | 0.523 |
| **0.850** | **0.225** | **0.850** | **0.631** | **0.552** |
| 0.800 | 0.276 | 0.800 | 0.707 | 0.594 |
| 0.750 | 0.326 | 0.750 | 0.760 | 0.626 |
| 0.700 | 0.368 | 0.700 | 0.794 | 0.646 |
| 0.600 | 0.492 | 0.602 | 0.881 | 0.730 |

**Selected operating point:**

- Target recall: **0.850**
- Optimized threshold: **0.225**
- OOF recall: 0.850
- OOF specificity: 0.631
- OOF precision: 0.552

> The threshold is selected using **training data only**. Test-set metrics are reserved for final evaluation.

## Artifacts & Next Steps

Running the pipeline exports the following artifacts:

| Artifact | Description |
|---|---|
| `diabetes_logreg_pipeline.joblib` | Serialized preprocessing + classifier pipeline |
| `cv_metrics.csv` | Fold-level cross-validation benchmarks |
| `test_metrics.json` | Test metrics with threshold metadata |
| Confusion Matrix | Classification error analysis |
| ROC Curve | Discrimination performance |
| Precision-Recall Curve | Precision-recall trade-off with operating point |

## Final project outcome

The project delivers a complete machine learning workflow, from exploratory data analysis and preprocessing to model selection, threshold optimization, and final test evaluation.

The final results demonstrate that:

- Logistic Regression achieved a CV ROC-AUC of **0.8419**, matching the more complex ensemble within the predefined tolerance.
- Out-of-fold threshold optimization identified **0.225** as the operating point for the target recall of **0.85**.
- The final model achieved **88.9% sensitivity** on the held-out test set, identifying **48 out of 54** positive cases.
- The evaluation includes confusion matrix analysis, ROC and Precision-Recall curves, and saved model and metric artifacts.
- The complete pipeline maintains separation between training, cross-validation, threshold selection, and final test evaluation.

**Project status: Completed.**

## Disclaimer

This project is an educational and research artifact.

It is **not** a clinical diagnostic tool and must not be used to make medical decisions. The model requires independent external validation on representative clinical populations before any potential medical application.

## Tech Stack

- Python
- pandas
- NumPy
- scikit-learn
- Matplotlib
- Seaborn
- Joblib
