import argparse
import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from src.data_loader import load_cmapss
from src.features import add_degradation_features, get_feature_columns
from src.evaluate import evaluate_predictions


def run_training_pipeline(subset: str = "FD002", data_dir: str = "data/raw"):
    model_out = f"models/xgb_rul_{subset.lower()}.joblib"
    train_df, test_df, true_rul = load_cmapss(data_dir, subset=subset)
    train_feat = add_degradation_features(train_df)
    test_feat = add_degradation_features(test_df)

    feature_cols = get_feature_columns(train_feat)
    X_train, y_train, groups = train_feat[feature_cols], train_feat["RUL"], train_feat["unit"]

    gkf = GroupKFold(n_splits=5)
    cv_rmses = []
    model_params = dict(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )

    for train_idx, val_idx in gkf.split(X_train, y_train, groups):
        model = XGBRegressor(**model_params)
        model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        val_preds = np.clip(model.predict(X_train.iloc[val_idx]), 0, 125)
        cv_rmses.append(evaluate_predictions(y_train.iloc[val_idx].values, val_preds)["RMSE"])

    print(f"[{subset}] 5-Fold GroupKFold CV RMSE: {np.mean(cv_rmses):.2f} (+/- {np.std(cv_rmses):.2f}) cycles")

    final_model = XGBRegressor(**model_params)
    final_model.fit(X_train, y_train)

    test_last = test_feat.groupby("unit").last().reset_index()
    test_preds = np.clip(final_model.predict(test_last[feature_cols]), 0, 125)
    y_test = true_rul["RUL"].clip(upper=125).values

    print(f"[{subset}] Unseen Test Set Performance:", evaluate_predictions(y_test, test_preds))
    joblib.dump({"model": final_model, "features": feature_cols}, model_out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=str, default="FD002", choices=["FD001", "FD002", "FD003", "FD004"])
    args = parser.parse_args()
    run_training_pipeline(subset=args.subset)
