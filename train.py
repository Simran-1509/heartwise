"""Train, evaluate and export the three HeartWise models. No network or pickle files.

Run with python train.py from the extracted project. Original row numbers are
zero-based, excluding the CSV header. Class 1 means UCI num in {1, 2, 3, 4}.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "data" / "cleveland.csv"
SHA256 = "868cd646a53ffbc55611192bae7496911a163937c185710f6b8aa11549b88df1"
FEATURES = "age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal".split()
NUMERIC = [0, 3, 4, 7, 9, 11]  # age, pressure, cholesterol, heart rate, ST change, vessels
CATEGORICAL = [1, 2, 5, 6, 8, 10, 12]
SEED = 42


def load_data():
    """Read the unmodified UCI repository CSV, keeping missing input values."""
    if hashlib.sha256(CSV.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Cleveland CSV differs from the bundled UCI file. Restore data/cleveland.csv.")
    raw = np.loadtxt(CSV, delimiter=",", skiprows=1)
    if raw.shape != (303, 14) or not np.isin(raw[:, -1], range(5)).all():
        raise ValueError("Unexpected UCI shape or disease codes.")
    return raw[:, :-1], (raw[:, -1] > 0).astype(int)


def make_pipeline(classifier):
    """Fit missing-value handling, scaling and category vocabularies inside each fold."""
    numbers = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categories = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    prep = ColumnTransformer([
        ("numbers", numbers, NUMERIC),
        ("categories", categories, CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", classifier)])


def score(pipeline, rows):
    """Educational score on a 0–100 scale, not a calibrated clinical probability.

    Use an increasing logistic transform to put the SVM margin on a bounded
    scale. This preserves its ranking and maps the zero margin to 50.
    """
    rows = np.asarray(rows, dtype=float)
    batch = np.atleast_2d(rows)
    if isinstance(pipeline["model"], SVC):
        values = expit(pipeline.decision_function(batch))
    else:
        values = pipeline.predict_proba(batch)[:, 1]
    return float(100 * values[0]) if rows.ndim == 1 else 100 * values


def metrics(y, predicted, scores):
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "auc": float(roc_auc_score(y, scores)),
    }


def cross_validate(prototype, X, y, folds):
    records = []
    for train, valid in folds:
        model = clone(prototype).fit(X[train], y[train])
        records.append(metrics(y[valid], model.predict(X[valid]), score(model, X[valid])))
    summary = {}
    for name in records[0]:
        values = [record[name] for record in records]
        summary[name] = [float(np.mean(values)), float(np.std(values))]
    return {"cv": summary, "folds": records}


def export_tree(estimator):
    """Branches hold [feature, split, left, right, fraction], leaves [-1, fraction]."""
    tree = estimator.tree_
    nodes = []
    for i in range(tree.node_count):
        values = tree.value[i, 0]
        positive = float(values[1] / values.sum())
        if tree.children_left[i] == -1:
            nodes.append([-1, positive])
        else:
            nodes.append([int(tree.feature[i]), float(tree.threshold[i]),
                          int(tree.children_left[i]), int(tree.children_right[i]), positive])
    return nodes


def export_models(fitted, default):
    """All final pipelines fit identical preprocessors on the same training rows."""
    prep = fitted["lr"]["prep"].named_transformers_
    scale = prep["numbers"]["scale"]
    encode = prep["categories"]["encode"]
    lr, rf, svm = (fitted[key]["model"] for key in ("lr", "rf", "svm"))
    return {
        "feature_order": FEATURES,
        "default": default,
        "preprocess": {
            "numeric": NUMERIC,
            "numeric_fill": prep["numbers"]["impute"].statistics_.tolist(),
            "mean": scale.mean_.tolist(),
            "scale": scale.scale_.tolist(),
            "categorical": CATEGORICAL,
            "categorical_fill": prep["categories"]["impute"].statistics_.tolist(),
            "categories": [items.astype(int).tolist() for items in encode.categories_],
        },
        "models": {
            "lr": {"coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])},
            "rf": {"trees": [export_tree(tree) for tree in rf.estimators_]},
            # _gamma is the fitted numeric value for gamma="scale" in the pinned sklearn.
            "svm": {"gamma": float(svm._gamma), "support": svm.support_vectors_.tolist(),
                    "dual": svm.dual_coef_[0].tolist(), "intercept": float(svm.intercept_[0])},
        },
    }


def reference_row(X_train):
    """Use training modes for categories and vessel count, rounded medians otherwise."""
    row = []
    for i, col in enumerate(X_train.T):
        if i in CATEGORICAL or i == FEATURES.index("ca"):
            # Bincount picks the smallest code when multiple modes are tied.
            row.append(int(np.bincount(col[np.isfinite(col)].astype(int)).argmax()))
        elif i == FEATURES.index("oldpeak"):
            row.append(round(float(np.nanmedian(col)), 1))
        else:
            row.append(int(np.floor(np.nanmedian(col) + 0.5)))
    return row


def build():
    """Return the portable model bundle, validation report, and fitted sklearn pipelines."""
    X, y = load_data()
    train, test = train_test_split(
        np.arange(len(y)), test_size=0.20, stratify=y, random_state=SEED
    )
    X_train, y_train = X[train], y[train]
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(splitter.split(X_train, y_train))
    candidates = {
        "rf": make_pipeline(RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=1)),
        "lr": make_pipeline(LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)),
        "svm": make_pipeline(SVC(C=1.0, kernel="rbf", gamma="scale", probability=False)),
    }

    with threadpool_limits(limits=1):
        results = {key: cross_validate(pipe, X_train, y_train, folds)
                   for key, pipe in candidates.items()}
        # Fix the displayed default before evaluating the untouched holdout.
        # In an exact tie, Python's max preserves the candidate order above.
        default = max(results, key=lambda key: results[key]["cv"]["auc"][0])
        fitted = {key: pipe.fit(X_train, y_train) for key, pipe in candidates.items()}
        bundle = export_models(fitted, default)
        bundle["reference"] = reference_row(X_train)
        for key, pipe in fitted.items():
            predicted = pipe.predict(X[test])
            scores = score(pipe, X[test])
            fpr, tpr, _ = roc_curve(y[test], scores, drop_intermediate=False)
            results[key].update({
                "test": metrics(y[test], predicted, scores),
                "matrix": confusion_matrix(y[test], predicted, labels=[0, 1]).tolist(),
                "roc": np.column_stack((fpr, tpr)).tolist(),
            })

    report = {
        "default": default,
        "selection": "Largest mean training-fold ROC AUC. Exact tie order is rf, lr, svm.",
        "conventions": {
            "positive": "UCI num 1 to 4. Negative is num 0.",
            "metrics": "Fractions. CV entries are [mean, population standard deviation].",
            "matrix": "Rows actual 0, 1. Columns predicted 0, 1.",
            "roc": "Held-out [false positive rate, true positive rate] pairs.",
            "indices": "Original CSV row numbers starting at zero after the header.",
        },
        "seed": SEED,
        "csv_sha256": SHA256,
        "n_train": len(train),
        "n_test": len(test),
        "train_class_counts": np.bincount(y_train).tolist(),
        "test_class_counts": np.bincount(y[test]).tolist(),
        "test_indices": test.tolist(),
        "fold_validation_indices": [train[valid].tolist() for _, valid in folds],
        "models": results,
    }
    return bundle, report, fitted


def main():
    bundle, report, _ = build()
    (ROOT / "data" / "model.json").write_text(
        json.dumps(bundle, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    (ROOT / "validation.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Selected by training CV AUC:", report["default"])
    for key, result in report["models"].items():
        mean, sd = result["cv"]["auc"]
        print(f"{key:3}  CV AUC {mean:.4f} +/- {sd:.4f}   holdout {result['test']}")
        print("     Confusion matrix", result["matrix"])


if __name__ == "__main__":
    main()

