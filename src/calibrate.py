import json
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
PROC = BASE / "data" / "processed"
MODELS = BASE / "models"

groups = json.load(open(PROC / "feature_groups.json"))
FEATURES = (groups["temporal"] + groups["holiday"] + groups["lag"]
            + groups["rolling"] + groups["derived"] + groups["price"]
            + groups["categorical"])
bp_all = json.load(open(MODELS / "best_params.json"))

d1 = pd.read_parquet(PROC / "features_h1.parquet", columns=["Date"])
dates = np.sort(d1["Date"].unique())
CUT = dates[int(len(dates) * 0.8)]

ALPHA = 0.2          # target coverage = 80%
SEASON = pd.Timestamp("2011-11-15")
cal_info, rows = {}, []

for h in [1, 7, 28]:
    d = pd.read_parquet(PROC / f"features_h{h}.parquet")
    d = d.sort_values(["Date", "StockCode"]).reset_index(drop=True)
    train = d[d["target_date"] <= CUT]
    test = d[d["Date"] >= CUT].reset_index(drop=True)

    origin_dates = np.sort(train["Date"].unique())
    cal_start = origin_dates[int(len(origin_dates) * 0.85)]
    fit_rows = train[train["target_date"] < cal_start]
    cal_rows = train[train["Date"] >= cal_start]

    bp = dict(bp_all[f"h{h}"])
    rounds = bp.pop("n_rounds")
    base = {**bp, "objective": "quantile", "verbose": -1, "seed": 42}

    models = {}
    for q in [0.1, 0.9]:
        ds = lgb.Dataset(fit_rows[FEATURES], fit_rows["y"],
                         categorical_feature=["sku_id"])
        m = lgb.train({**base, "alpha": q}, ds, num_boost_round=rounds)
        m.save_model(str(MODELS / f"q{int(q*100)}c_h{h}.txt"))
        models[q] = m

    def raw_interval(df_):
        lo = models[0.1].predict(df_[FEATURES])
        hi = models[0.9].predict(df_[FEATURES])
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return np.maximum(lo, 0), np.maximum(hi, 0)

    # conformal offset Q from the calibration set
    lo_c, hi_c = raw_interval(cal_rows)
    yc = cal_rows["y"].values
    scores = np.maximum(lo_c - yc, yc - hi_c)
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n)
    Q = float(np.quantile(scores, level, method="higher"))

    # apply to the test set
    lo_t, hi_t = raw_interval(test)
    lo2, hi2 = lo_t - Q, hi_t + Q
    cross = lo2 > hi2                       # only possible when Q < 0
    mid = (lo_t + hi_t) / 2
    lo2 = np.where(cross, mid, lo2)
    hi2 = np.where(cross, mid, hi2)
    lo2, hi2 = np.maximum(lo2, 0), np.maximum(hi2, 0)

    # keep p10 <= p50 <= p90 using the earlier median model
    pred = pd.read_parquet(PROC / f"predictions_h{h}.parquet")
    assert np.allclose(pred["y"].values, test["y"].values)
    p50 = pred["p50"].values
    lo2, hi2 = np.minimum(lo2, p50), np.maximum(hi2, p50)

    y = test["y"].values
    season = (test["target_date"] >= SEASON).values

    def cov(lo, hi, mask=None):
        ok = (y >= lo) & (y <= hi)
        return float(100 * (ok if mask is None else ok[mask]).mean())

    rows.append({
        "horizon": h, "Q": round(Q, 2),
        "cov_before": round(float(100 * ((y >= pred["p10"]) & (y <= pred["p90"])).mean()), 1),
        "cov_after": round(cov(lo2, hi2), 1),
        "cov_NovDec": round(cov(lo2, hi2, season), 1),
        "width_before": round(float((pred["p90"] - pred["p10"]).mean()), 1),
        "width_after": round(float((hi2 - lo2).mean()), 1),
    })

    pred["p10_cal"], pred["p90_cal"] = lo2, hi2
    pred.to_parquet(PROC / f"predictions_cal_h{h}.parquet", index=False)
    cal_info[f"h{h}"] = {"Q": Q, "cal_start": str(pd.Timestamp(cal_start).date())}

print("=== Interval calibration (target coverage = 80%) ===")
print(pd.DataFrame(rows).to_string(index=False))
json.dump(cal_info, open(MODELS / "calibration.json", "w"), indent=2)
print("\nSaved predictions_cal_h*.parquet and models/calibration.json")