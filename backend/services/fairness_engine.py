"""Fairness engine service.

Core logic for training baseline classifiers, computing fairness metrics
using Fairlearn, and generating traffic-light severity assessments.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score, recall_score
)
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
)

# Module-level cache for trained models and data splits
_cache = {}


def _identify_positive_class(series: pd.Series):
    """Identify the positive class in a binary target variable."""
    unique_vals = series.unique()
    for v in unique_vals:
        v_str = str(v).lower().strip()
        if any(p in v_str for p in [">50k", "yes", "1", "true", "approved", "accept"]):
            return v
    # Default: use the second unique value (or last)
    return unique_vals[-1] if len(unique_vals) > 1 else unique_vals[0]


def _prepare_data(df: pd.DataFrame, target: str, protected: str):
    """Prepare data for model training.

    Encodes the target to binary, separates features, and creates
    train/test splits with a preprocessing pipeline.
    """
    df_clean = df.dropna(subset=[target]).copy()

    # Validate target is binary or can be made binary
    n_unique = df_clean[target].nunique()
    if n_unique > 10:
        raise ValueError(
            f"Target variable '{target}' has {n_unique} unique values. "
            f"Please select a binary outcome column (e.g., 'income', 'loan_approved'). "
            f"Columns with more than 10 categories cannot be used as a target."
        )
    if n_unique < 2:
        raise ValueError(
            f"Target variable '{target}' has only 1 unique value. "
            f"A binary target with at least 2 values is required."
        )

    # Validate protected attribute exists and has groups
    if protected not in df_clean.columns:
        raise ValueError(f"Protected attribute '{protected}' not found in dataset.")

    # Encode target to binary
    positive_class = _identify_positive_class(df_clean[target])
    y = (df_clean[target] == positive_class).astype(int)

    # Features (exclude target, keep protected for metric computation)
    feature_cols = [c for c in df_clean.columns if c != target]
    X = df_clean[feature_cols].copy()

    # Identify column types
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical_cols = X.select_dtypes(include=["number"]).columns.tolist()

    # Build preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ],
        remainder="passthrough"
    )

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Get protected attribute values for test set
    sensitive_train = X_train[protected].values
    sensitive_test = X_test[protected].values

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "sensitive_train": sensitive_train,
        "sensitive_test": sensitive_test,
        "preprocessor": preprocessor,
        "feature_cols": feature_cols,
        "categorical_cols": categorical_cols,
        "numerical_cols": numerical_cols,
        "positive_class": positive_class,
        "df_clean": df_clean,
    }


def _compute_group_metrics(y_true, y_pred, sensitive, groups) -> list[dict]:
    """Compute per-group confusion matrix metrics."""
    results = []
    for group in groups:
        mask = sensitive == group
        if mask.sum() == 0:
            continue

        y_t = y_true[mask]
        y_p = y_pred[mask]
        
        if len(np.unique(y_t)) < 2:
            # Only one class present in this group
            tn, fp, fn, tp = 0, 0, 0, 0
            cm = confusion_matrix(y_t, y_p, labels=[0, 1])
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
        else:
            tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()

        total = tn + fp + fn + tp
        results.append({
            "group": str(group),
            "count": int(total),
            "selection_rate": round(float(y_p.mean()), 4),
            "tpr": round(float(tp / (tp + fn)) if (tp + fn) > 0 else 0, 4),
            "fpr": round(float(fp / (fp + tn)) if (fp + tn) > 0 else 0, 4),
            "tnr": round(float(tn / (tn + fp)) if (tn + fp) > 0 else 0, 4),
            "fnr": round(float(fn / (fn + tp)) if (fn + tp) > 0 else 0, 4),
            "precision": round(float(tp / (tp + fp)) if (tp + fp) > 0 else 0, 4),
            "accuracy": round(float((tp + tn) / total) if total > 0 else 0, 4),
        })

    return results


def _severity(value: float, metric_type: str) -> str:
    """Determine traffic-light severity for a metric value.

    Returns "green", "yellow", or "red".
    """
    if metric_type == "ratio":
        # For ratios like Disparate Impact (closer to 1.0 is better)
        if value >= 0.8:
            return "green"
        elif value >= 0.6:
            return "yellow"
        else:
            return "red"
    elif metric_type == "difference":
        # For differences (closer to 0 is better)
        abs_val = abs(value)
        if abs_val <= 0.1:
            return "green"
        elif abs_val <= 0.2:
            return "yellow"
        else:
            return "red"
    return "yellow"


def _generate_summary(metrics: dict, protected: str, privileged: str) -> str:
    """Generate a plain-language bias summary."""
    parts = []
    di = metrics["disparate_impact"]
    dp_diff = metrics["demographic_parity_diff"]
    eo_diff = metrics["equal_opportunity_diff"]

    if di < 0.8:
        gap_pct = round((1 - di) * 100, 1)
        parts.append(
            f"⚠️ The model shows significant disparate impact: the unprivileged group "
            f"receives positive outcomes at a rate {gap_pct}% lower than the "
            f"'{privileged}' group."
        )
    else:
        parts.append(
            f"✅ Disparate Impact ratio is {round(di, 3)}, which is within acceptable range (≥ 0.8)."
        )

    if abs(dp_diff) > 0.1:
        parts.append(
            f"⚠️ Demographic Parity Difference is {round(dp_diff, 3)}, indicating "
            f"unequal selection rates across groups."
        )

    if abs(eo_diff) > 0.1:
        parts.append(
            f"⚠️ Equal Opportunity Difference is {round(eo_diff, 3)}, meaning the model "
            f"makes more false-negative errors for some groups than others."
        )

    if not any("⚠️" in p for p in parts):
        parts.append("Overall, the model appears to be reasonably fair across the analyzed groups.")
    else:
        parts.append(
            "Mitigation is recommended to reduce these disparities before deployment."
        )

    return " ".join(parts)


def train_and_audit(
    df: pd.DataFrame,
    target: str,
    protected: str,
    privileged_group: str,
    dataset_id: str = "default",
) -> dict:
    """Train a baseline model and compute all fairness metrics.

    This is the main entry point for the fairness audit. It:
    1. Prepares and splits the data
    2. Trains a LogisticRegression baseline
    3. Computes fairness metrics using Fairlearn
    4. Generates per-group metrics and traffic-light severities
    5. Caches the model and data for mitigation use

    Returns a dict matching the FairnessMetrics schema.
    Raises ValueError with a user-friendly message on invalid input.
    """
    data = _prepare_data(df, target, protected)

    # Build and train pipeline
    pipeline = Pipeline([
        ("preprocessor", data["preprocessor"]),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipeline.fit(data["X_train"], data["y_train"])

    # Predict
    y_pred = pipeline.predict(data["X_test"])

    # Overall accuracy
    overall_acc = accuracy_score(data["y_test"], y_pred)

    # Fairness metrics via Fairlearn
    sensitive_test = data["sensitive_test"]

    # Demographic Parity
    dp_diff = demographic_parity_difference(
        data["y_test"], y_pred, sensitive_features=sensitive_test
    )
    dp_ratio = demographic_parity_ratio(
        data["y_test"], y_pred, sensitive_features=sensitive_test
    )

    # Equalized Odds Difference
    try:
        eo_diff = equalized_odds_difference(
            data["y_test"], y_pred, sensitive_features=sensitive_test
        )
    except Exception:
        eo_diff = 0.0

    # Equal Opportunity (TPR difference)
    mf = MetricFrame(
        metrics=recall_score,
        y_true=data["y_test"],
        y_pred=y_pred,
        sensitive_features=sensitive_test,
    )
    tpr_by_group = mf.by_group
    equal_opp_diff = float(tpr_by_group.max() - tpr_by_group.min())
    
    # If privileged group has higher TPR, make it negative to indicate disadvantage to others
    if privileged_group in tpr_by_group.index:
        priv_tpr = tpr_by_group[privileged_group]
        unpriv_tpr = tpr_by_group.drop(privileged_group).mean()
        if priv_tpr > unpriv_tpr:
            equal_opp_diff = -equal_opp_diff

    # Per-group metrics
    groups = sorted(pd.Series(sensitive_test).unique())
    group_metrics = _compute_group_metrics(
        data["y_test"].values, y_pred, sensitive_test, groups
    )

    # Unprivileged groups
    unpriv_groups = [str(g) for g in groups if str(g) != str(privileged_group)]

    # Severity assessment
    severity = {
        "disparate_impact": _severity(dp_ratio, "ratio"),
        "demographic_parity_diff": _severity(dp_diff, "difference"),
        "equal_opportunity_diff": _severity(equal_opp_diff, "difference"),
        "equalized_odds_diff": _severity(eo_diff, "difference"),
    }

    metrics = {
        "disparate_impact": round(float(dp_ratio), 4),
        "demographic_parity_diff": round(float(dp_diff), 4),
        "equal_opportunity_diff": round(float(equal_opp_diff), 4),
        "equalized_odds_diff": round(float(eo_diff), 4),
    }

    summary = _generate_summary(metrics, protected, privileged_group)

    # Cache for mitigation
    _cache[dataset_id] = {
        "data": data,
        "pipeline": pipeline,
        "y_pred": y_pred,
        "metrics": metrics,
    }

    return {
        "dataset_id": dataset_id,
        "target_variable": target,
        "protected_attribute": protected,
        "privileged_group": str(privileged_group),
        "unprivileged_groups": unpriv_groups,
        "overall_accuracy": round(float(overall_acc), 4),
        **metrics,
        "group_metrics": group_metrics,
        "severity": severity,
        "summary": summary,
    }


def get_cached_data(dataset_id: str) -> dict | None:
    """Retrieve cached model and data for mitigation."""
    return _cache.get(dataset_id)
