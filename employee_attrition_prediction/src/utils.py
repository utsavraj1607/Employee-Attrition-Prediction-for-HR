import pandas as pd

RISK_THRESHOLDS = {"low": 0.30, "medium": 0.60}


def categorize_risk(prob: float) -> str:
    """
    Map an attrition probability to a Low / Medium / High risk category.

    Thresholds (documented, not scientifically universal - chosen for this
    project to give a roughly interpretable three-tier split):
        prob >= 0.60            -> High
        0.30 <= prob < 0.60     -> Medium
        prob < 0.30             -> Low
    """
    if prob >= RISK_THRESHOLDS["medium"]:
        return "High"
    elif prob >= RISK_THRESHOLDS["low"]:
        return "Medium"
    return "Low"


def attrition_rate(df: pd.DataFrame, group_col: str, target_col: str = "Attrition") -> pd.DataFrame:
    """Return attrition rate (mean of binary target) grouped by a column."""
    return (
        df.groupby(group_col)[target_col]
        .mean()
        .sort_values(ascending=False)
        .rename("Attrition_Rate")
        .to_frame()
    )


def format_prediction_output(probability: float) -> dict:
    """Format a single prediction into the standard project output shape."""
    label = "Yes" if probability >= 0.5 else "No"
    return {
        "Predicted Attrition": label,
        "Attrition Probability": f"{probability * 100:.1f}%",
        "Risk Level": categorize_risk(probability),
    }
