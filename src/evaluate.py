import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error


def phm08_asymmetric_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate the NASA PHM08 asymmetric penalty score (lower is better).
    Late predictions (d > 0, i.e., over-estimating RUL) are penalized
    more heavily than early predictions (d < 0).
    """
    d = y_pred - y_true
    scores = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(scores))


def assign_maintenance_tier(rul_values: np.ndarray) -> list:
    """Map numeric RUL cycles into operational fleet maintenance tiers."""
    tiers = []
    for rul in rul_values:
        if rul < 20:
            tiers.append("Red (<20 cycles: Ground / Pull)")
        elif rul <= 50:
            tiers.append("Amber (20-50 cycles: Schedule Inspection)")
        else:
            tiers.append("Green (>50 cycles: Nominal)")
    return tiers


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute RMSE, asymmetric PHM08 score, and Red-tier recall."""
    rmse = root_mean_squared_error(y_true, y_pred)
    asym_score = phm08_asymmetric_score(y_true, y_pred)

    true_tiers = pd.Series(assign_maintenance_tier(y_true))
    pred_tiers = pd.Series(assign_maintenance_tier(y_pred))

    red_mask = true_tiers.str.startswith("Red")
    red_recall = (
        (pred_tiers[red_mask].str.startswith("Red")).mean()
        if red_mask.sum() > 0
        else 0.0
    )

    return {
        "RMSE": round(rmse, 2),
        "PHM08_Score": round(asym_score, 2),
        "Red_Tier_Recall": round(float(red_recall) * 100, 1),
    }
