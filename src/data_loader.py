import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

COLUMNS = ["unit", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"] + [
    f"s{i}" for i in range(1, 22)
]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
OP_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]


def normalize_by_operating_regime(
    train_df: pd.DataFrame, test_df: pd.DataFrame, n_regimes: int = 6
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Cluster operational settings into flight regimes (altitude/Mach/TRA)
    and Z-score normalize each sensor within its respective regime.
    """
    train_df = train_df.copy()
    test_df = test_df.copy()

     # Ensure all sensor columns are float64 before assigning Z-scores
    train_df[SENSOR_COLS] = train_df[SENSOR_COLS].astype("float64")
    test_df[SENSOR_COLS] = test_df[SENSOR_COLS].astype("float64")

    # Scale op settings before KMeans so altitude (0-42k) doesn't dominate Mach (0-0.84)
    op_scaler = StandardScaler()
    train_ops = op_scaler.fit_transform(train_df[OP_COLS])
    test_ops = op_scaler.transform(test_df[OP_COLS])

    kmeans = KMeans(n_clusters=n_regimes, random_state=42, n_init=10)
    train_df["regime"] = kmeans.fit_predict(train_ops)
    test_df["regime"] = kmeans.predict(test_ops)

    # Compute regime-specific sensor mean and std strictly from training data
    for regime_id in range(n_regimes):
        tr_mask = train_df["regime"] == regime_id
        te_mask = test_df["regime"] == regime_id

        means = train_df.loc[tr_mask, SENSOR_COLS].mean()
        stds = train_df.loc[tr_mask, SENSOR_COLS].std().replace(0, 1.0)

        train_df.loc[tr_mask, SENSOR_COLS] = (
            train_df.loc[tr_mask, SENSOR_COLS] - means
        ) / stds
        if te_mask.any():
            test_df.loc[te_mask, SENSOR_COLS] = (
                test_df.loc[te_mask, SENSOR_COLS] - means
            ) / stds

    return train_df, test_df


def load_cmapss(data_dir: str, subset: str = "FD002", rul_cap: int = 125):
    """Load any C-MAPSS subset (FD001-FD004) with automatic regime normalization."""
    train_df = pd.read_csv(f"{data_dir}/train_{subset}.txt", sep=r"\s+", header=None, names=COLUMNS)
    test_df = pd.read_csv(f"{data_dir}/test_{subset}.txt", sep=r"\s+", header=None, names=COLUMNS)
    true_rul = pd.read_csv(f"{data_dir}/RUL_{subset}.txt", sep=r"\s+", header=None, names=["RUL"])

    # Compute clipped Remaining Useful Life for training engines
    max_cycles = train_df.groupby("unit")["cycle"].transform("max")
    train_df["RUL"] = (max_cycles - train_df["cycle"]).clip(upper=rul_cap)

    # Apply 6-regime normalization for multi-condition datasets (FD002, FD004)
    if subset in {"FD002", "FD004"}:
        train_df, test_df = normalize_by_operating_regime(train_df, test_df, n_regimes=6)
    else:
        train_df["regime"] = 0
        test_df["regime"] = 0

    # Drop any sensors that remain completely constant across the dataset
    flat_sensors = [col for col in SENSOR_COLS if train_df[col].std() < 1e-6]
    train_df = train_df.drop(columns=flat_sensors)
    test_df = test_df.drop(columns=flat_sensors)

    return train_df, test_df, true_rul
