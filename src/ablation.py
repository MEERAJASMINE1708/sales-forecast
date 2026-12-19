import json
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from scipy import stats

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
PROC = BASE / "data" / "processed"
MODELS = BASE / "models"

groups = json.load(open(PROC / "feature_groups.json"))
bp = json.load(open(MODELS / "best_params.json"))["h1"]
rounds = bp.pop("n_rounds")
params = {**bp, "objective": "regression", "verbose": -1, "seed": 42}

# same split as train.py
d1 = pd.read_parquet(PROC / "features_h1.parquet")
d1 = d1.sort_values(["Date", "StockCode"]).reset_index(drop=True)
dates = np.sort(d1["Date"].unique())
CUT = dates[int(len(dates) * 0.8)]
train = d1[d1["target_date"] <= CUT]
test = d1[d1["Date"] >= CUT]
y = test["y"].values
season = (test["target_date"] >= pd.Timestamp("2011-11-15")).values
print(f"Test rows: {len(test):,} | Nov15-Dec8 slice rows: {season.sum():,}")

full = ["temporal", "holiday", "lag", "rolling", "derived", "price", "categorical"]
configs = {
    "A paper baseline (leaky price)":
        ["temporal", "lag", "rolling", "derived", "price_leaky", "categorical"],
    "B A with past-only price":
        ["temporal", "lag", "rolling", "derived", "price", "categorical"],
    "C A + holiday":
        ["temporal", "lag", "rolling", "derived", "price_leaky", "categorical", "holiday"],
    "D PROPOSED (B + holiday)": full,
}
for g in ["rolling", "temporal", "lag", "derived", "price", "categorical"]:
    configs[f"D minus {g}"] = [x for x in full if x != g]

rows, errs = [], {}
base_name = "A paper baseline (leaky price)"
for name, gl in configs.items():
    cols = [c for g in gl for c in groups[g]]
    cat = [c for c in ["sku_id"] if c in cols]
    ds = lgb.Dataset(train[cols], train["y"], categorical_feature=cat)
    m = lgb.train(params, ds, num_boost_round=rounds)
    p = np.maximum(m.predict(test[cols]), 0)
    err = y - p
    errs[name] = np.abs(err)
    rows.append({
        "config": name, "n_feat": len(cols),
        "RMSE": np.sqrt(np.mean(err ** 2)),
        "MAE": np.mean(np.abs(err)),
        "R2": 1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2),
        "RMSE_NovDec": np.sqrt(np.mean(err[season] ** 2)),
    })
    print("done:", name)

tab = pd.DataFrame(rows).set_index("config")
tab["dMAE_vs_A"] = [errs[n].mean() - errs[base_name].mean() for n in tab.index]
tab["p_vs_A"] = [1.0 if n == base_name else
                 stats.ttest_rel(errs[base_name], errs[n])[1] for n in tab.index]

pd.set_option("display.width", 200)
print("\n=== Ablation (1-day ahead, test set) ===")
print(tab.round(4).to_string())
print("\ndMAE_vs_A < 0 means better than the paper baseline.")
tab.round(5).to_csv(PROC / "ablation.csv")
print("Saved data/processed/ablation.csv")