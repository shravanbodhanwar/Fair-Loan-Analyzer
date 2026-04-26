"""Data inspection and EDA service.

Handles automatic detection of protected attributes, distribution analysis,
correlation scanning for proxy variables, and label bias detection.
"""

import pandas as pd
import numpy as np

# Known protected attribute name patterns
PROTECTED_PATTERNS = [
    "gender", "sex", "race", "ethnicity", "ethnic", "religion",
    "age", "disability", "marital", "nationality", "native",
    "color", "caste", "tribe", "orientation", "pregnant"
]


def detect_protected_attributes(df: pd.DataFrame) -> list[str]:
    """Auto-detect likely protected attributes by column name heuristics.

    Checks column names against common protected attribute patterns and
    validates using cardinality (protected attrs typically have low cardinality).
    """
    detected = []
    for col in df.columns:
        col_lower = col.lower().replace("_", " ").replace("-", " ")
        for pattern in PROTECTED_PATTERNS:
            if pattern in col_lower:
                # Verify it's categorical or low-cardinality
                if df[col].nunique() <= 50:
                    detected.append(col)
                    break
    return detected


def compute_column_distribution(df: pd.DataFrame, col: str) -> dict:
    """Compute distribution statistics for a single column."""
    result = {
        "column": col,
        "dtype": str(df[col].dtype),
        "unique_count": int(df[col].nunique()),
        "missing_count": int(df[col].isna().sum()),
        "missing_pct": round(float(df[col].isna().mean()) * 100, 2),
    }

    if df[col].dtype in ["object", "category", "bool"] or df[col].nunique() <= 15:
        # Categorical: return value counts
        vc = df[col].value_counts().head(20)
        result["values"] = {str(k): int(v) for k, v in vc.items()}
    else:
        # Numerical: return stats and histogram
        desc = df[col].describe()
        result["stats"] = {
            "mean": round(float(desc["mean"]), 2),
            "std": round(float(desc["std"]), 2),
            "min": round(float(desc["min"]), 2),
            "max": round(float(desc["max"]), 2),
            "median": round(float(desc["50%"]), 2),
        }
        # Generate histogram data
        counts, bin_edges = np.histogram(df[col].dropna(), bins=20)
        result["histogram"] = {
            "bins": [round(float(b), 2) for b in bin_edges],
            "counts": [int(c) for c in counts],
        }

    return result


def analyze_protected_attribute(
    df: pd.DataFrame, target: str, protected: str
) -> dict:
    """Analyze outcome distribution across groups of a protected attribute.

    Returns selection rates, representation stats, and label bias indicators.
    """
    result = {
        "attribute": protected,
        "groups": {},
        "representation": {},
        "label_bias": {},
    }

    total = len(df)
    for group_val in df[protected].unique():
        group_df = df[df[protected] == group_val]
        group_size = len(group_df)

        # Representation
        result["representation"][str(group_val)] = {
            "count": int(group_size),
            "percentage": round(group_size / total * 100, 2),
        }

        # Selection / outcome rate
        if target in df.columns:
            # Handle binary target
            target_vals = df[target].unique()
            positive_val = target_vals[-1]  # Assume last unique value is positive
            if df[target].dtype == "object":
                # Try to identify the positive class
                for v in target_vals:
                    if any(p in str(v).lower() for p in [">50k", "yes", "1", "true", "approved"]):
                        positive_val = v
                        break

            pos_rate = float((group_df[target] == positive_val).mean())
            result["groups"][str(group_val)] = {
                "selection_rate": round(pos_rate, 4),
                "positive_count": int((group_df[target] == positive_val).sum()),
                "total_count": int(group_size),
            }

    # Calculate max disparity
    if result["groups"]:
        rates = [g["selection_rate"] for g in result["groups"].values()]
        if max(rates) > 0:
            result["label_bias"]["max_rate"] = round(max(rates), 4)
            result["label_bias"]["min_rate"] = round(min(rates), 4)
            result["label_bias"]["disparity_ratio"] = round(min(rates) / max(rates), 4)
            result["label_bias"]["gap"] = round(max(rates) - min(rates), 4)

    return result


def detect_proxy_variables(
    df: pd.DataFrame, protected: str, threshold: float = 0.3
) -> list[dict]:
    """Detect proxy variables that correlate strongly with a protected attribute.

    Uses Cramér's V for categorical-categorical and point-biserial for
    categorical-numerical relationships.
    """
    proxies = []
    
    # Encode protected attribute
    if df[protected].dtype == "object":
        protected_encoded = pd.Categorical(df[protected]).codes
    else:
        protected_encoded = df[protected]

    for col in df.columns:
        if col == protected:
            continue
        try:
            if df[col].dtype in ["object", "category"] or df[col].nunique() <= 15:
                # Cramér's V approximation using chi-squared
                contingency = pd.crosstab(df[col], df[protected])
                from scipy import stats as scipy_stats
                chi2 = scipy_stats.chi2_contingency(contingency)[0]
                n = len(df)
                k = min(contingency.shape) - 1
                if k > 0 and n > 0:
                    cramers_v = np.sqrt(chi2 / (n * k))
                    if cramers_v >= threshold:
                        proxies.append({
                            "column": col,
                            "correlation": round(float(cramers_v), 4),
                            "method": "cramers_v"
                        })
            else:
                # Point-biserial for numerical columns
                corr = abs(float(np.corrcoef(protected_encoded, df[col].fillna(0))[0, 1]))
                if corr >= threshold:
                    proxies.append({
                        "column": col,
                        "correlation": round(corr, 4),
                        "method": "correlation"
                    })
        except Exception:
            continue

    return sorted(proxies, key=lambda x: x["correlation"], reverse=True)


def run_full_eda(df: pd.DataFrame, protected_attrs: list[str] = None) -> dict:
    """Run full exploratory data analysis on a dataset.

    Returns distributions for all columns, auto-detected protected attributes,
    and protected attribute analysis if a target variable is identifiable.
    """
    if protected_attrs is None:
        protected_attrs = detect_protected_attributes(df)

    distributions = []
    for col in df.columns:
        distributions.append(compute_column_distribution(df, col))

    return {
        "row_count": len(df),
        "column_count": len(df.columns),
        "distributions": distributions,
        "protected_attributes": protected_attrs,
    }
