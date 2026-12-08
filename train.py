from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "pima-indians-diabetes.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_REPEATS = 5
N_SPLITS = 5
AUC_TOL = 0.005

# Two operating modes
TARGET_RECALL_SCREENING = 0.85   # high sensitivity, many false alarms
TARGET_RECALL_BALANCED = 0.75    # fewer false alarms, more missed cases

ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
LOG_COLS = ["Insulin", "DiabetesPedigreeFunction", "Age"]
COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
    "BMI", "DiabetesPedigreeFunction", "Age", "Outcome",
]


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place pima-indians-diabetes.csv in the data/ directory."
        )
    df = pd.read_csv(DATA_PATH, names=COLUMNS)
    if df.shape[1] != len(COLUMNS) or df.empty:
        raise ValueError(f"Unexpected dataset shape: {df.shape}")
    if df["Outcome"].isna().any() or not set(df["Outcome"].unique()).issubset({0, 1}):
        raise ValueError("Outcome must contain only non-missing binary labels (0 and 1).")
    df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)
    X = df.drop(columns="Outcome")
    y = df["Outcome"].astype(int)
    return X, y


def build_candidates() -> dict:
    logreg = Pipeline([
        ("log", ColumnTransformer(
            [("log", FunctionTransformer(np.log1p), LOG_COLS)],
            remainder="passthrough",
        )),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=1.0, max_iter=2000)),
    ])

    random_forest = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            max_features="sqrt",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )),
    ])

    hist_gradient_boosting = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.05,
        max_iter=100,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
    )

    return {
        "LogReg": logreg,
        "RandomForest": random_forest,
        "HistGB": hist_gradient_boosting,
        "Ensemble": VotingClassifier(
            estimators=[
                ("lr", clone(logreg)),
                ("rf", clone(random_forest)),
                ("hgb", clone(hist_gradient_boosting)),
            ],
            voting="soft",
        ),
    }


def repeated_oof_probabilities(estimator, X, y) -> np.ndarray:
    """Return one OOF probability per sample for each CV repetition."""
    predictions = []
    for repeat in range(N_REPEATS):
        cv = StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE + repeat,
        )
        probabilities = cross_val_predict(
            clone(estimator), X, y, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        predictions.append(probabilities)
    return np.asarray(predictions)


def get_operating_point(y_true, probabilities, target_recall) -> dict:
    fpr, tpr, thresholds = roc_curve(y_true, probabilities)
    eligible = np.flatnonzero(tpr >= target_recall)
    if len(eligible) == 0:
        raise RuntimeError(f"Target recall {target_recall} cannot be reached.")
    # roc_curve thresholds ordered high→low; first eligible = highest thr that meets target
    i = int(eligible[0])
    pos = float(np.sum(y_true))
    neg = float(len(y_true) - pos)
    return {
        "target_recall": float(target_recall),
        "threshold": float(thresholds[i]),
        "recall": float(tpr[i]),
        "specificity": float(1.0 - fpr[i]),
        "precision": float(tpr[i] * pos / (tpr[i] * pos + fpr[i] * neg + 1e-12)),
    }


def evaluate_at_threshold(y_true, probabilities, threshold: float) -> dict:
    pred = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, pred).ravel())
    recall_ci = binomtest(tp, tp + fn).proportion_ci(method="wilson")
    specificity_ci = binomtest(tn, tn + fp).proportion_ci(method="wilson")
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "recall": float(tp / (tp + fn)),
        "recall_ci_95_wilson": [float(recall_ci.low), float(recall_ci.high)],
        "specificity": float(tn / (tn + fp)),
        "specificity_ci_95_wilson": [float(specificity_ci.low), float(specificity_ci.high)],
        "precision": float(tp / max(tp + fp, 1)),
        "f1": float(f1_score(y_true, pred)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
    }


def save_plots(y_test, probabilities, screening_pred, balanced_pred,
               thr_s, thr_b, test_auc):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, pred, title in [
        (axes[0], screening_pred, f"Screening (thr={thr_s:.3f})"),
        (axes[1], balanced_pred, f"Balanced (thr={thr_b:.3f})"),
    ]:
        sns.heatmap(
            confusion_matrix(y_test, pred), annot=True, fmt="d", cmap="Blues",
            cbar=False, xticklabels=["No Diabetes", "Diabetes"],
            yticklabels=["No Diabetes", "Diabetes"], ax=ax,
        )
        ax.set(xlabel="Predicted", ylabel="Actual", title=title)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, probabilities)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"ROC-AUC = {test_auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    for pred, thr, label, color in [
        (screening_pred, thr_s, "screening", "red"),
        (balanced_pred, thr_b, "balanced", "green"),
    ]:
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        ax.scatter(fp / (fp + tn), tp / (tp + fn), color=color, zorder=5,
                   label=f"{label} thr={thr:.3f}")
    ax.set(xlabel="False Positive Rate", ylabel="Recall (TPR)", title="ROC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "roc_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    prec, rec, _ = precision_recall_curve(y_test, probabilities)
    ap = average_precision_score(y_test, probabilities)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, label=f"AP = {ap:.3f}")
    for pred, thr, label, color in [
        (screening_pred, thr_s, "screening", "red"),
        (balanced_pred, thr_b, "balanced", "green"),
    ]:
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        ax.scatter(tp / (tp + fn), tp / max(tp + fp, 1), color=color, zorder=5,
                   label=f"{label} thr={thr:.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "precision_recall_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Diabetes Screening Pipeline — Pima Indians")
    print("=" * 60)

    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}, positives in test: {int(y_test.sum())}")

    candidates = build_candidates()

    print("\nRunning repeated stratified CV (5x5) ...")
    oof_store = {}
    rows = []
    for name, estimator in candidates.items():
        oof = repeated_oof_probabilities(estimator, X_train, y_train)
        oof_store[name] = oof
        aucs = [roc_auc_score(y_train, p) for p in oof]
        aps = [average_precision_score(y_train, p) for p in oof]
        rows.append({
            "model": name,
            "roc_auc": float(np.mean(aucs)),
            "roc_auc_std": float(np.std(aucs)),
            "pr_auc": float(np.mean(aps)),
        })

    cv_df = pd.DataFrame(rows)
    cv_df.to_csv(REPORT_DIR / "cv_metrics.csv", index=False)
    print("\nCV metrics:")
    print(cv_df.round(4).to_string(index=False))

    best_auc = cv_df["roc_auc"].max()
    selected_name = "LogReg"
    for preferred in candidates:
        match = cv_df.loc[cv_df["model"] == preferred]
        if not match.empty and match.iloc[0]["roc_auc"] >= best_auc - AUC_TOL:
            selected_name = preferred
            break
    print(f"\nSelected model (parsimony <= {AUC_TOL}): {selected_name}")

    y_pool = np.tile(y_train.to_numpy(), N_REPEATS)
    p_pool = oof_store[selected_name].ravel()

    tradeoff_rows = [
        get_operating_point(y_pool, p_pool, t)
        for t in (0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60)
    ]
    threshold_df = pd.DataFrame(tradeoff_rows)
    threshold_df.to_csv(REPORT_DIR / "threshold_analysis.csv", index=False)
    print("\nThreshold trade-off (OOF on train):")
    print(threshold_df.round(3).to_string(index=False))

    thr_screening = get_operating_point(y_pool, p_pool, TARGET_RECALL_SCREENING)["threshold"]
    thr_balanced = get_operating_point(y_pool, p_pool, TARGET_RECALL_BALANCED)["threshold"]
    print(f"\nScreening threshold (target recall {TARGET_RECALL_SCREENING}): {thr_screening:.3f}")
    print(f"Balanced  threshold (target recall {TARGET_RECALL_BALANCED}): {thr_balanced:.3f}")

    final_model = clone(candidates[selected_name]).fit(X_train, y_train)
    test_proba = final_model.predict_proba(X_test)[:, 1]

    screening = evaluate_at_threshold(y_test, test_proba, thr_screening)
    balanced = evaluate_at_threshold(y_test, test_proba, thr_balanced)

    print("\n--- Test results: SCREENING mode ---")
    print(f"  Threshold:   {screening['threshold']:.3f}")
    print(f"  ROC-AUC:     {screening['roc_auc']:.3f}")
    print(f"  Recall:      {screening['recall']:.3f}  ({screening['TP']}/{screening['TP']+screening['FN']})")
    print(f"  Specificity: {screening['specificity']:.3f}")
    print(f"  Precision:   {screening['precision']:.3f}")
    print(f"  FP / FN:     {screening['FP']} / {screening['FN']}")

    print("\n--- Test results: BALANCED mode ---")
    print(f"  Threshold:   {balanced['threshold']:.3f}")
    print(f"  ROC-AUC:     {balanced['roc_auc']:.3f}")
    print(f"  Recall:      {balanced['recall']:.3f}  ({balanced['TP']}/{balanced['TP']+balanced['FN']})")
    print(f"  Specificity: {balanced['specificity']:.3f}")
    print(f"  Precision:   {balanced['precision']:.3f}")
    print(f"  FP / FN:     {balanced['FP']} / {balanced['FN']}")

    metrics = {
        "best_model": selected_name,
        "modes": {
            "screening": {
                "target_recall": TARGET_RECALL_SCREENING,
                "threshold": thr_screening,
                "test_metrics": screening,
            },
            "balanced": {
                "target_recall": TARGET_RECALL_BALANCED,
                "threshold": thr_balanced,
                "test_metrics": balanced,
            },
        },
        "feature_names": X.columns.tolist(),
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "test_positive_cases": int(y_test.sum()),
        },
        "cross_validation": {
            "n_splits": N_SPLITS,
            "n_repeats": N_REPEATS,
            "auc_tolerance": AUC_TOL,
        },
    }
    (REPORT_DIR / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    joblib.dump(final_model, MODEL_DIR / "diabetes_logreg_pipeline.joblib")

    screening_pred = (test_proba >= thr_screening).astype(int)
    balanced_pred = (test_proba >= thr_balanced).astype(int)
    report = classification_report(
        y_test, screening_pred,
        target_names=["No Diabetes", "Diabetes"], digits=3,
    )
    (REPORT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    save_plots(
        y_test, test_proba, screening_pred, balanced_pred,
        thr_screening, thr_balanced, screening["roc_auc"],
    )

    print("\nArtifacts saved to models/ and reports/.")
    print("Done.")


if __name__ == "__main__":
    main()
