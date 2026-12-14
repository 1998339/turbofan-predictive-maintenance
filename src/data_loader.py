import pandas as pd
import numpy as np

COLUMNS = ["unit", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"] + [
    f"s{i}" for i in range(1, 22)
]

# Sensors in FD001 that remain constant or carry zero predictive variance
FLAT_SENSORS_FD001 = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]


def load_cmapss_fd001(data_dir: str, rul_cap: int = 125):
    train_path = f"{data_dir}/train_FD001.txt"
    test_path = f"{data_dir}/test_FD001.txt"
    rul_path = f"{data_dir}/RUL_FD001.txt"

    train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=COLUMNS)
    test_df = pd.read_csv(test_path, sep=r"\s+", header=None, names=COLUMNS)
    true_rul = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["RUL"])

    # Calculate training RUL: max cycle for each engine minus current cycle
    max_cycles = train_df.groupby("unit")["cycle"].transform("max")
    train_df["RUL"] = (max_cycles - train_df["cycle"]).clip(upper=rul_cap)

    # Drop uninformative sensors
    train_df = train_df.drop(columns=FLAT_SENSORS_FD001)
    test_df = test_df.drop(columns=FLAT_SENSORS_FD001)

    return train_df, test_df, true_rul
