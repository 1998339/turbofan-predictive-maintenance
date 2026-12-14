# Turbofan Engine Predictive Maintenance & Multi-Regime Degradation Analysis

An end-to-end Prognostics and Health Management (PHM) pipeline built on **NASA's C-MAPSS Turbofan Engine Degradation Dataset (`FD001`, `FD002`, and `FD004`)**. This project isolates true mechanical wear from flight-envelope variations (altitude, Mach number, and throttle settings) to estimate **Remaining Useful Life (RUL)** and classify fleet assets into actionable maintenance tiers.

---

## Executive Summary & Operational Impact
Unscheduled engine removals drive high maintenance costs and aircraft downtime, while premature pulls waste remaining component life. By combining **K-Means flight-regime normalization**, **rolling sensor trend engineering**, and **asymmetric risk evaluation**, this pipeline:
* **Separates flight-envelope noise from component degradation** across 6 operating regimes (sea-level takeoff through high-altitude cruise).
* **Prevents data leakage** using strict engine-grouped cross-validation (`GroupKFold`) and training-only regime standardization.
* **Prioritizes flight safety** using NASA's asymmetric PHM08 penalty score, penalizing late failure predictions exponentially more than early maintenance alerts.

![Sensor Degradation Trends](reports/figures/sensor_degradation_trends.png)

---

## Multi-Regime Benchmark Results (`FD001` – `FD004`)

| Dataset | Operating Conditions | Fault Modes | 5-Fold CV RMSE | Unseen Test RMSE | PHM08 Score | Red-Tier Recall (<20 cyc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FD001`** | 1 (Sea Level) | 1 (HPC) | **17.16 ± 0.47 cyc** | **15.86 cyc** | **486.34** | **84.6%** |
| **`FD002`** | 6 (Altitude / Mach / TRA) | 1 (HPC) | **17.92 ± 0.80 cyc** | **15.64 cyc** | **1,271.35** | **86.8%** |
| **`FD004`** | 6 (Altitude / Mach / TRA) | 2 (HPC + Fan) | **16.51 ± 0.97 cyc** | **18.78 cyc** | **2,819.04** | **72.5%** |

### Flight-Regime Normalization Impact (`FD002` & `FD004`)
In multi-condition subsets, raw temperature and pressure telemetry fluctuate sharply as engines transition across altitudes and throttle settings. Fitting a 6-cluster `KMeans` model on scaled operational settings (`op_setting_1/2/3`) and applying regime-specific Z-score standardization strips out flight-condition shifts to expose the underlying monotonic degradation curve:

![Regime Normalization Effect](reports/figures/regime_normalization_effect.png)

---

## Methodology & Engineering Decisions
1. **Flight-Regime Clustering & Standardization (`src/data_loader.py`):** Clustered operational settings into 6 flight regimes (`KMeans(n_clusters=6)`) and applied regime-specific Z-score normalization fit strictly on training engines, while retaining `regime` as a feature so XGBoost conditions splits on current flight stress.
2. **Piecewise RUL Clipping:** Capped maximum healthy RUL at **125 cycles** so the regressor focuses model capacity on the active wear phase rather than healthy baseline operation.
3. **Rolling Trend Feature Engineering (`src/features.py`):** Computed 5-cycle and 15-cycle rolling means (to suppress transient sensor noise) alongside linear degradation slopes (`delta / window`) grouped strictly by engine `unit` ID.
4. **Maintenance Decision Tiers (`src/evaluate.py`):** Mapped continuous RUL predictions into three fleet readiness buckets:
   * **Green (> 50 cycles):** Nominal operation
   * **Amber (20–50 cycles):** Schedule upcoming borescope / phase inspection
   * **Red (< 20 cycles):** Ground asset / pull engine for overhaul

![RUL Prediction Performance](reports/figures/rul_prediction_performance.png)

---

## Repository Structure
```text
├── data/raw/              # NASA C-MAPSS .txt files (gitignored)
├── src/
│   ├── data_loader.py     # Multi-subset ingestion, K-Means regime normalization, and clipped RUL
│   ├── features.py        # Rolling averages and rate-of-change degradation trend features
│   ├── train.py           # Leak-free GroupKFold CV and XGBoost training CLI (--subset)
│   ├── evaluate.py        # RMSE, PHM08 asymmetric penalty, and Red-tier recall
│   └── visualize.py       # Generates README degradation, regime normalization, and RUL charts
├── models/                # Saved model artifacts (gitignored)
└── reports/figures/       # High-resolution charts for reporting
```

---

## Quickstart
1. Download the [NASA C-MAPSS Dataset](https://kaggle.com) and place the `FD001`, `FD002`, and `FD004` `.txt` files inside `data/raw/`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Train and evaluate any subset (`FD001`, `FD002`, `FD003`, or `FD004`):
   ```bash
   python -m src.train --subset FD001
   python -m src.train --subset FD002
   python -m src.train --subset FD004
   ```
4. Regenerate all `README.md` charts:
   ```bash
   python -m src.visualize
   ```
