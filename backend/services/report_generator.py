"""Report generator service. Compiles audit data into a structured report."""

from datetime import datetime


def generate_report(dataset_info, eda=None, audit=None, mitigation=None):
    """Generate a complete fairness audit report."""
    recommendations = []

    if audit:
        di = audit.get("disparate_impact", 1.0)
        if di < 0.6:
            recommendations.append(
                "CRITICAL: Disparate Impact is severely below the 0.8 threshold. "
                "Apply pre-processing reweighing immediately before deployment."
            )
        elif di < 0.8:
            recommendations.append(
                "WARNING: Disparate Impact is below the 0.8 threshold. "
                "Consider applying mitigation techniques to improve fairness."
            )
        else:
            recommendations.append(
                "Disparate Impact is within acceptable range. Continue monitoring."
            )

        if abs(audit.get("demographic_parity_diff", 0)) > 0.1:
            recommendations.append(
                "Demographic Parity shows significant group differences. "
                "Review selection rates across groups."
            )

        if abs(audit.get("equal_opportunity_diff", 0)) > 0.1:
            recommendations.append(
                "Equal Opportunity difference detected — the model makes more "
                "errors for certain groups. Consider in-processing mitigation."
            )

    if mitigation:
        acc_trade = mitigation.get("accuracy_tradeoff", 0)
        if abs(acc_trade) < 0.02:
            recommendations.append(
                "Mitigation improved fairness with minimal accuracy impact (<2%). "
                "Strongly recommend deploying the mitigated model."
            )
        elif abs(acc_trade) < 0.05:
            recommendations.append(
                "Mitigation improved fairness with moderate accuracy tradeoff. "
                "Review the tradeoff and decide based on organizational priorities."
            )
        else:
            recommendations.append(
                "Mitigation caused notable accuracy reduction. Consider trying "
                "alternative strategies or adjusting the fairness constraints."
            )

    if not recommendations:
        recommendations.append("Upload a dataset and run a bias audit to get recommendations.")

    return {
        "dataset_info": dataset_info,
        "eda": eda,
        "audit": audit,
        "mitigation": mitigation,
        "timestamp": datetime.now().isoformat(),
        "recommendations": recommendations,
    }
