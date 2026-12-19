import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
PROC = BASE / "data" / "processed"
MODELS = BASE / "models"
MODELS.mkdir(exist_ok=True)

# ---------- 1. Baseline feature set (paper's setup) ----------
groups = json.load(open(PROC / "feature_groups.json"))
FEATURES = (groups["temporal"] + groups["lag"] + groups["rolling"]
            + groups["derived"] + groups["price_leaky"] + groups["categorical"])
print("Baseline features:", len(FEATURES))

# ---------- 2. Load 1-day-ahead table and split by time ----------
df = pd.read_parquet(PROC / "features_h1.parquet")
df = df.sort_values(["Date", "StockCode"]).reset_index(drop=True)

dates = np.sort(df["Date"].unique())
cut = dates[int(len(dates) * 0.8)]
train = df[df["Date"] < cut]
test = df[df["Date"] >= cut]
print(f"Train rows: {len(train):,}  Test rows: {len(test):,}")
print(f"Train: {train['Date'].min().date()} to {train['Date'].max().date()}")
print(f"Test : {test['Date'].min().date()} to {test['Date'].max().date()}")

# ---------- 3. Train LightGBM (paper's Table 7 hyperparameters) ----------
params = {
    "objective": "regression",
    "metric": "rmse",
    "num_leaves": 48,
    "max_depth": 4,
    "learning_rate": 0.0146,
    "min_data_in_leaf": 100,
    "seed": 42,
    "verbose": -1,
}
dtrain = lgb.Dataset(train[FEATURES], label=train["y"],
                     categorical_feature=["sku_id"])
model = lgb.train(params, dtrain, num_boost_round=366)
model.save_model(str(MODELS / "baseline_h1.txt"))

# ---------- 4. Predictions (demand cannot be negative) ----------
y = test["y"].values
pred_lgb = np.maximum(model.predict(test[FEATURES]), 0)
pred_naive = test["lag_0"].values            # demand on the origin day
pred_ma7 = test["roll_mean_7"].values        # 7-day moving average

# ---------- 5. Metrics ----------
mase_den = np.mean(np.abs(train["y"].values - train["lag_0"].values))

def score(y, p):
    err = y - p
    mae = np.mean(np.abs(err))
    return {
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(mae),
        "R2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
        "WAPE": float(100 * np.sum(np.abs(err)) / np.sum(np.abs(y))),
        "MASE": float(mae / mase_den),
    }

results = {
    "LightGBM baseline": score(y, pred_lgb),
    "Moving Average (7d)": score(y, pred_ma7),
    "Naive Lag-1": score(y, pred_naive),
}
table = pd.DataFrame(results).T.round(3)
print("\n=== 1-day-ahead results (test set) ===")
print(table)
print("\nPaper (different SKU set, for reference only): "
      "RMSE 33.71, R2 0.243, MASE 0.799")

# ---------- 6. Feature importance ----------
imp = pd.Series(model.feature_importance("gain"), index=FEATURES)
print("\nTop 10 features by gain:")
print((imp / imp.sum() * 100).sort_values(ascending=False).head(10).round(1))

# ---------- 7. Save for later steps ----------
with open(PROC / "baseline_metrics.json", "w") as f:
    json.dump(results, f, indent=2)
out = test[["StockCode", "Date", "target_date", "y"]].copy()
out["pred_baseline"] = pred_lgb
out["pred_naive"] = pred_naive
out["pred_ma7"] = pred_ma7
out.to_parquet(PROC / "baseline_preds.parquet", index=False)
print("\nSaved baseline_metrics.json, baseline_preds.parquet, models/baseline_h1.txt")