import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from src.data_loader import load_cmapss_fd001
from src.features import add_degradation_features, get_feature_columns
from src.evaluate import evaluate_predictions


def run_training_pipeline(data_dir: str = "data/raw", model_out: str = "models/xgb_rul_fd001.joblib"):
    # 1. Load & engineer rolling trend features
    train_df, test_df, true_rul = load_cmapss_fd001(data_dir)
    train_feat = add_degradation_features(train_df)
    test_feat = add_degradation_features(test_df)

    feature_cols = get_feature_columns(train_feat)
    X_train = train_feat[feature_cols]
    y_train = train_feat["RUL"]
    groups = train_feat["unit"]

    # 2. Leak-free GroupKFold Cross-Validation
    gkf = GroupKFold(n_splits=5)
    cv_rmses = []

    model_params = dict(
        n_estimators=250,
        max_depth=4,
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
        metrics = evaluate_predictions(y_train.iloc[val_idx].values, val_preds)
        cv_rmses.append(metrics["RMSE"])

    print(f"5-Fold GroupKFold CV RMSE: {np.mean(cv_rmses):.2f} (+/- {np.std(cv_rmses):.2f}) cycles")

    # 3. Fit final model on all training engines & evaluate on last cycle of each test engine
    final_model = XGBRegressor(**model_params)
    final_model.fit(X_train, y_train)

    test_last_cycle = test_feat.groupby("unit").last().reset_index()
    test_preds = np.clip(final_model.predict(test_last_cycle[feature_cols]), 0, 125)
    y_test_clipped = true_rul["RUL"].clip(upper=125).values

    test_metrics = evaluate_predictions(y_test_clipped, test_preds)
    print("Unseen Test Set Performance (FD001):", test_metrics)

    # 4. Save trained artifact
    joblib.dump({"model": final_model, "features": feature_cols}, model_out)
    print(f"Model saved to {model_out}")


if __name__ == "__main__":
    run_training_pipeline()
