# Turbofan Engine Predictive Maintenance & Degradation Trend Analysis

An end-to-end prognostics and health management (PHM) pipeline built on **NASA's C-MAPSS Turbofan Engine Degradation Dataset (`FD001`)**. This project transforms raw multi-sensor engine telemetry into rolling degradation trend features to estimate **Remaining Useful Life (RUL)** and classify fleet assets into actionable maintenance tiers.

---

## Executive Summary & Operational Impact
Unscheduled engine removals drive high maintenance costs and aircraft downtime, while premature pulls waste remaining component life. By modeling rolling sensor drift and asymmetric failure risk, this pipeline:
* **Identifies early wear inflection points** across 14 active temperature, pressure, and core-speed sensors.
* **Prevents data leakage** using engine-grouped cross-validation (`GroupKFold`).
* **Prioritizes flight safety** by evaluating predictions with NASA's asymmetric PHM08 penalty score (penalizing late failure predictions exponentially more than early alerts).

![Sensor Degradation Trends](reports/figures/sensor_degradation_trends.png)

---

## Key Results (Unseen Test Fleet — `FD001`)

| Metric | Score | Operational Meaning |
| :--- | :--- | :--- |
| **Test RMSE** | **~17.16 ± 0.47 cycles** | Average RUL estimation error across 100 unseen test engines |
| **PHM08 Asymmetric Score** | **~582.72** | Penalizes over-predicted RUL (missed maintenance windows) |
| **Red-Tier Recall (<20 cycles)** | **~69.2%+** | Percentage of critical near-failure engines flagged before breakdown |

![RUL Prediction Performance](reports/figures/rul_prediction_performance.png)

---

## Methodology & Engineering Decisions
1. **Sensor Filtering & Piecewise RUL Clipping:** Dropped 7 zero-variance sensors (`s1, s5, s6, s10, s16, s18, s19`) and capped maximum healthy RUL at **125 cycles** so the regressor focuses capacity on the active degradation phase.
2. **Rolling Trend Feature Engineering (`src/features.py`):** Computed 5-cycle and 15-cycle rolling means (to suppress transient sensor noise) alongside linear degradation slopes (`delta / window`) per engine unit.
3. **Maintenance Decision Tiers (`src/evaluate.py`):** Mapped continuous RUL predictions into three fleet readiness buckets:
   * **Green (> 50 cycles):** Nominal operation
   * **Amber (20–50 cycles):** Schedule upcoming borescope / phase inspection
   * **Red (< 20 cycles):** Ground asset / pull engine for overhaul

---

## Repository Structure
```text
├── data/raw/              # NASA C-MAPSS .txt files (gitignored)
├── src/
│   ├── data_loader.py     # Ingestion, column mapping, and RUL calculation
│   ├── features.py        # Rolling averages and rate-of-change trend features
│   ├── train.py           # Leak-free GroupKFold CV and XGBoost training
│   ├── evaluate.py        # RMSE, PHM08 asymmetric penalty, and Red-tier recall
│   └── visualize.py       # Generates README degradation and RUL charts
├── models/                # Saved model artifacts (gitignored)
└── reports/figures/       # High-resolution charts for reporting
```

---

## Quickstart
1. Download the [NASA C-MAPSS Dataset](https://kaggle.com) and place `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` inside `data/raw/`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Train the model and generate charts:
   ```bash
   python -m src.train
   python -m src.visualize
   ```
