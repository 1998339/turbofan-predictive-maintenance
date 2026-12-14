import pandas as pd
import numpy as np

# Key sensors in FD001 that exhibit strong monotonic degradation trends
TREND_SENSORS = [
    "s2",   # LPC outlet temperature
    "s3",   # HPC outlet temperature
    "s4",   # LPT outlet temperature
    "s7",   # Total pressure at HPC outlet
    "s8",   # Physical fan speed
    "s9",   # Physical core speed
    "s11",  # Static pressure at HPC outlet
    "s12",  # Ratio of fuel flow to Ps30
    "s13",  # Corrected fan speed
    "s14",  # Corrected core speed
    "s15",  # Bypass ratio
    "s17",  # Bleed enthalpy
    "s20",  # HPT coolant bleed
    "s21",  # LPT coolant bleed
]


def add_degradation_features(
    df: pd.DataFrame, windows: tuple = (5, 15)
) -> pd.DataFrame:
    """
    Engineer rolling mean and rate-of-change (trend slope) features
    grouped strictly by engine unit ID to prevent cross-engine leakage.
    """
    df = df.sort_values(["unit", "cycle"]).copy()

    for window in windows:
        for sensor in TREND_SENSORS:
            if sensor not in df.columns:
                continue

            # Smoothed rolling mean to reduce single-cycle sensor noise
            df[f"{sensor}_roll_mean_{window}"] = (
                df.groupby("unit")[sensor]
                .transform(lambda x: x.rolling(window, min_periods=1).mean())
            )

            # Linear rate of change (delta per cycle) over the window
            df[f"{sensor}_trend_{window}"] = (
                df.groupby("unit")[sensor]
                .transform(lambda x: x.diff(periods=window).fillna(0) / window)
            )

    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return all model input columns (excluding identifiers and target RUL)."""
    exclude = {"unit", "cycle", "op_setting_1", "op_setting_2", "op_setting_3", "RUL"}
    return [col for col in df.columns if col not in exclude]
