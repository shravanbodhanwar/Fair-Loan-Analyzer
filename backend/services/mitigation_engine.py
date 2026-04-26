"""Mitigation engine service.

Implements three bias mitigation strategies:
1. Pre-processing: Reweighing the dataset
2. In-processing: Fairlearn ExponentiatedGradient with DemographicParity
3. Post-processing: Fairlearn ThresholdOptimizer
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, recall_score
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.metrics import (
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    MetricFrame,
)
from services.fairness_engine import (
    get_cached_data, _compute_group_metrics, _severity, _generate_summary,
)

STRATEGY_INFO = {
    "reweighing": {
        "name": "Pre-processing: Reweighing",
        "description": "Adjusts sample weights so the algorithm pays equal attention to all demographic groups during training.",
    },
    "constrained": {
        "name": "In-processing: Constrained Learning",
        "description": "Uses Fairlearn's ExponentiatedGradient with a Demographic Parity constraint during model training.",
    },
    "threshold": {
        "name": "Post-processing: Threshold Optimizer",
        "description": "Adjusts the decision threshold differently for each group after the model has been trained.",
    },
}


def _metrics_from_preds(y_true, y_pred, sensitive, privileged_group, groups):
    dp_diff = demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive)
    dp_ratio = demographic_parity_ratio(y_true, y_pred, sensitive_features=sensitive)
    try:
        eo_diff = equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive)
    except Exception:
        eo_diff = 0.0
    mf = MetricFrame(metrics=recall_score, y_true=y_true, y_pred=y_pred, sensitive_features=sensitive)
    tpr_by_group = mf.by_group
    equal_opp_diff = float(tpr_by_group.max() - tpr_by_group.min())
    if privileged_group in tpr_by_group.index and tpr_by_group[privileged_group] > tpr_by_group.drop(privileged_group).mean():
        equal_opp_diff = -equal_opp_diff
    acc = accuracy_score(y_true, y_pred)
    yt = y_true.values if hasattr(y_true, 'values') else y_true
    gm = _compute_group_metrics(yt, y_pred, sensitive, groups)
    unpriv = [str(g) for g in groups if str(g) != str(privileged_group)]
    metrics = {
        "disparate_impact": round(float(dp_ratio), 4),
        "demographic_parity_diff": round(float(dp_diff), 4),
        "equal_opportunity_diff": round(float(equal_opp_diff), 4),
        "equalized_odds_diff": round(float(eo_diff), 4),
    }
    sev = {k: _severity(v, "ratio" if k == "disparate_impact" else "difference") for k, v in metrics.items()}
    return {"overall_accuracy": round(float(acc), 4), **metrics, "group_metrics": gm, "severity": sev,
            "summary": _generate_summary(metrics, "attr", privileged_group), "unprivileged_groups": unpriv}


def apply_mitigation(dataset_id, target, protected, privileged_group, strategy):
    cached = get_cached_data(dataset_id)
    if not cached:
        raise ValueError("Run an audit first.")
    data = cached["data"]
    groups = sorted(pd.Series(data["sensitive_test"]).unique())
    before = cached["metrics"]
    before_acc = accuracy_score(data["y_test"], cached["y_pred"])

    if strategy == "reweighing":
        n = len(data["y_train"])
        weights = np.ones(n)
        for g in np.unique(data["sensitive_train"]):
            mask_g = data["sensitive_train"] == g
            for label in [0, 1]:
                mask_l = data["y_train"].values == label
                mask_gl = mask_g & mask_l
                obs = mask_gl.sum() / n
                exp = (mask_g.sum() / n) * (mask_l.sum() / n)
                if obs > 0:
                    weights[mask_gl] = exp / obs
        pp = data["preprocessor"]
        X_tr = pp.fit_transform(data["X_train"])
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X_tr, data["y_train"], sample_weight=weights)
        y_pred = clf.predict(pp.transform(data["X_test"]))
    elif strategy == "constrained":
        X_tr = data["preprocessor"].fit_transform(data["X_train"])
        X_te = data["preprocessor"].transform(data["X_test"])
        mig = ExponentiatedGradient(estimator=LogisticRegression(max_iter=1000, random_state=42), constraints=DemographicParity())
        mig.fit(X_tr, data["y_train"], sensitive_features=data["sensitive_train"])
        y_pred = mig.predict(X_te)
    elif strategy == "threshold":
        post = ThresholdOptimizer(estimator=cached["pipeline"], constraints="demographic_parity", prefit=True)
        post.fit(data["X_test"], data["y_test"], sensitive_features=data["sensitive_test"])
        y_pred = post.predict(data["X_test"], sensitive_features=data["sensitive_test"], random_state=42)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    after = _metrics_from_preds(data["y_test"], y_pred, data["sensitive_test"], privileged_group, groups)
    before_gm = _compute_group_metrics(data["y_test"].values, cached["y_pred"], data["sensitive_test"], groups)
    unpriv = [str(g) for g in groups if str(g) != str(privileged_group)]
    before_full = {"dataset_id": dataset_id, "target_variable": target, "protected_attribute": protected,
                   "privileged_group": privileged_group, "unprivileged_groups": unpriv,
                   "overall_accuracy": round(float(before_acc), 4), **before, "group_metrics": before_gm,
                   "severity": {k: _severity(v, "ratio" if k == "disparate_impact" else "difference") for k, v in before.items()},
                   "summary": _generate_summary(before, protected, privileged_group)}
    after_full = {"dataset_id": dataset_id, "target_variable": target, "protected_attribute": protected,
                  "privileged_group": privileged_group, **after}
    impr = {}
    for m in ["disparate_impact", "demographic_parity_diff", "equal_opportunity_diff", "equalized_odds_diff"]:
        if m == "disparate_impact":
            impr[m] = round(after[m] - before[m], 4)
        else:
            impr[m] = round(abs(before[m]) - abs(after[m]), 4)
    info = STRATEGY_INFO[strategy]
    return {"strategy": strategy, "strategy_name": info["name"], "strategy_description": info["description"],
            "before": before_full, "after": after_full, "accuracy_tradeoff": round(after["overall_accuracy"] - before_acc, 4),
            "fairness_improvement": impr}


def recommend_strategy(dataset_id):
    cached = get_cached_data(dataset_id)
    if not cached:
        return "threshold"
    m = cached["metrics"]
    if m["disparate_impact"] < 0.6:
        return "reweighing"
    elif abs(m["equal_opportunity_diff"]) > 0.15:
        return "constrained"
    return "threshold"
