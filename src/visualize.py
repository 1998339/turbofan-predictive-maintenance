import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_cmapss
from src.features import add_degradation_features

sns.set_theme(style="whitegrid", context="talk")


def generate_readme_figures(
    data_dir: str = "data/raw",
    model_path: str = "models/xgb_rul_fd001.joblib",
    out_dir: str = "reports/figures",
):
    """Generate FD001 sensor degradation trends and RUL prediction scatter plot."""
    train_df, test_df, true_rul = load_cmapss(data_dir, subset="FD001")

    # --- Figure 1: Sensor Degradation Trends (Final 125 Cycles) ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=False)
    key_sensors = [
        ("s4", "LPT Outlet Temp (s4)"),
        ("s11", "HPC Static Pressure (s11)"),
        ("s14", "Corrected Core Speed (s14)"),
    ]

    sample_units = train_df["unit"].unique()[:15]
    for ax, (col, title) in zip(axes, key_sensors):
        for u in sample_units:
            sub = train_df[train_df["unit"] == u].copy()
            sub["cycles_to_fail"] = sub["cycle"] - sub["cycle"].max()
            sub = sub[sub["cycles_to_fail"] >= -125]
            ax.plot(
                sub["cycles_to_fail"],
                sub[col].rolling(5, min_periods=1).mean(),
                alpha=0.35,
                color="#1f77b4",
            )
        ax.axvline(-20, color="#d62728", linestyle="--", linewidth=1.5, label="Red Tier (-20 cyc)")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Cycles Until Failure")
        ax.legend(loc="upper left", fontsize=9)

    plt.suptitle(
        "Turbofan Sensor Degradation Trends Across Fleet Lifecycle (FD001)",
        fontsize=15,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    plt.savefig(f"{out_dir}/sensor_degradation_trends.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- Figure 2: Predicted vs. Actual RUL with Maintenance Tiers ---
    artifact = joblib.load(model_path)
    model = artifact["model"]
    feature_cols = artifact["features"]

    test_feat = add_degradation_features(test_df)
    test_last = test_feat.groupby("unit").last().reset_index()

    y_true = true_rul["RUL"].clip(upper=125).values
    y_pred = np.clip(model.predict(test_last[feature_cols]), 0, 125)

    plt.figure(figsize=(8, 7))
    plt.axvspan(0, 20, color="#ffcccc", alpha=0.35, label="Red Zone (<20 cyc: Ground/Pull)")
    plt.axvspan(20, 50, color="#fff2cc", alpha=0.45, label="Amber Zone (20-50 cyc: Inspect)")
    plt.scatter(y_true, y_pred, alpha=0.8, edgecolor="k", s=65, color="#2b5c8f")
    plt.plot([0, 125], [0, 125], "k--", linewidth=1.5, label="Ideal Prediction")

    plt.title("Test Fleet RUL Predictions vs. Actuals (FD001)", fontsize=14, fontweight="bold")
    plt.xlabel("Actual Remaining Useful Life (Cycles)")
    plt.ylabel("Predicted Remaining Useful Life (Cycles)")
    plt.xlim(0, 130)
    plt.ylim(0, 130)
    plt.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/rul_prediction_performance.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"FD001 charts saved successfully to {out_dir}/")


def plot_regime_normalization_effect(
    data_dir: str = "data/raw",
    out_dir: str = "reports/figures",
):
    """Compare raw vs. flight-regime Z-score normalized sensor telemetry for FD002."""
    raw_df = pd.read_csv(
        f"{data_dir}/train_FD002.txt",
        sep=r"\s+",
        header=None,
        names=["unit", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
        + [f"s{i}" for i in range(1, 22)],
    )
    norm_df, _, _ = load_cmapss(data_dir, subset="FD002")

    unit_raw = raw_df[raw_df["unit"] == 1]
    unit_norm = norm_df[norm_df["unit"] == 1]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Left: Raw telemetry masked by altitude/Mach jumps
    axes[0].plot(unit_raw["cycle"], unit_raw["s4"], color="#7f7f7f", alpha=0.85, linewidth=1.3)
    axes[0].set_title(
        "Before: Raw LPT Temp (s4) Across 6 Flight Regimes", fontsize=12, fontweight="bold"
    )
    axes[0].set_xlabel("Flight Cycle")
    axes[0].set_ylabel("Raw Sensor Reading (°R)")

    # Right: Regime-normalized telemetry revealing smooth degradation curve
    axes[1].plot(unit_norm["cycle"], unit_norm["s4"], color="#1f77b4", alpha=0.4, label="Regime Z-Score")
    axes[1].plot(
        unit_norm["cycle"],
        unit_norm["s4"].rolling(10, min_periods=1).mean(),
        color="#d62728",
        linewidth=2.2,
        label="10-Cycle Rolling Trend",
    )
    axes[1].set_title(
        "After: Regime-Normalized Degradation Trend (FD002 Unit 1)", fontsize=12, fontweight="bold"
    )
    axes[1].set_xlabel("Flight Cycle")
    axes[1].set_ylabel("Normalized Z-Score (σ)")
    axes[1].legend(loc="upper left", fontsize=10)

    plt.suptitle(
        "Isolating Mechanical Wear from Operating-Condition Shifts (FD002)",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    plt.savefig(f"{out_dir}/regime_normalization_effect.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Regime normalization chart saved successfully to {out_dir}/")


if __name__ == "__main__":
    generate_readme_figures()
    plot_regime_normalization_effect()

