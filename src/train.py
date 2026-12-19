import json
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
from pathlib import Path
from scipy import stats
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE = Path(__file__).resolve().parent.parent
PROC = BASE / "data" / "processed"
MODELS = BASE / "models"
MODELS.mkdir(exist_ok=True)

import os
N_TRIALS = int(os.environ.get("N_TRIALS", 30))
HORIZONS = [1, 7, 28]
QUANTILES = [0.1, 0.5, 0.9]

# ---------- Proposed feature set ----------
groups = json.load(open(PROC / "feature_groups.json"))
FEATURES = (groups["temporal"] + groups["holiday"] + groups["lag"]
            + groups["rolling"] + groups["derived"] + groups["price"]
            + groups["categorical"])
print("Proposed features:", len(FEATURES))

# ---------- Common cut date (same as baseline) ----------
d1 = pd.read_parquet(PROC / "features_h1.parquet", columns=["Date"])
dates = np.sort(d1["Date"].unique())
CUT = dates[int(len(dates) * 0.8)]
print("Cut date:", pd.Timestamp(CUT).date())


def load(h):
    d = pd.read_parquet(PROC / f"features_h{h}.parquet")
    d = d.sort_values(["Date", "StockCode"]).reset_index(drop=True)
    train = d[d["target_date"] <= CUT]      # no label overlap with test
    test = d[d["Date"] >= CUT]
    return train, test


def tune(train):
    X, y = train[FEATURES], train["y"]
    tscv = TimeSeriesSplit(n_splits=3)

    def objective(trial):
        p = {
            "objective": "regression", "metric": "rmse",
            "verbose": -1, "seed": 42,
            "num_leaves": trial.suggest_int("num_leaves", 10, 80),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 5, 100),
        }
        scores, iters = [], []
        for tr, va in tscv.split(X):
            dtr = lgb.Dataset(X.iloc[tr], y.iloc[tr], categorical_feature=["sku_id"])
            dva = lgb.Dataset(X.iloc[va], y.iloc[va], reference=dtr)
            m = lgb.train(p, dtr, num_boost_round=1000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
            scores.append(m.best_score["valid_0"]["rmse"])
            iters.append(m.best_iteration)
        trial.set_user_attr("n_rounds", int(np.mean(iters)))
        return float(np.mean(scores))

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=N_TRIALS)
    rounds = max(50, int(study.best_trial.user_attrs["n_rounds"] * 1.1))
    return study.best_params, rounds


def fit(train, params, rounds, objective="regression", alpha=None):
    p = {**params, "objective": objective, "verbose": -1, "seed": 42}
    if alpha is not None:
        p["alpha"] = alpha
    ds = lgb.Dataset(train[FEATURES], train["y"], categorical_feature=["sku_id"])
    return lgb.train(p, ds, num_boost_round=rounds)


def score(y, p, mase_den):
    err = y - p
    mae = np.mean(np.abs(err))
    return {
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(mae),
        "R2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
        "WAPE": float(100 * np.sum(np.abs(err)) / np.sum(np.abs(y))),
        "MASE": float(mae / mase_den),
    }


def pinball(y, p, q):
    d = y - p
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


all_scores, range_rows, best_params_all = {}, [], {}

for h in HORIZONS:
    print(f"\n===== Horizon {h} day(s) =====")
    train, test = load(h)
    print(f"Train rows: {len(train):,}   Test rows: {len(test):,}")
    y = test["y"].values
    mase_den = np.mean(np.abs(train["y"].values - train["lag_0"].values))

    print(f"Tuning with Optuna ({N_TRIALS} trials)...")
    params, rounds = tune(train)
    best_params_all[f"h{h}"] = {**params, "n_rounds": rounds}
    print("Best params:", params, "| rounds:", rounds)

    # point model
    point = fit(train, params, rounds)
    point.save_model(str(MODELS / f"point_h{h}.txt"))
    pred_point = np.maximum(point.predict(test[FEATURES]), 0)

    # quantile models
    qpred = {}
    for q in QUANTILES:
        m = fit(train, params, rounds, objective="quantile", alpha=q)
        m.save_model(str(MODELS / f"q{int(q*100)}_h{h}.txt"))
        qpred[q] = m.predict(test[FEATURES])
    stack = np.sort(np.column_stack([qpred[0.1], qpred[0.5], qpred[0.9]]), axis=1)
    stack = np.maximum(stack, 0)                      # no crossing, no negatives
    p10, p50, p90 = stack[:, 0], stack[:, 1], stack[:, 2]

    # metrics
    all_scores[f"h{h} proposed"] = score(y, pred_point, mase_den)
    all_scores[f"h{h} MovingAvg7"] = score(y, test["roll_mean_7"].values, mase_den)
    range_rows.append({
        "horizon": h,
        "pinball_p10": pinball(y, p10, 0.1),
        "pinball_p50": pinball(y, p50, 0.5),
        "pinball_p90": pinball(y, p90, 0.9),
        "coverage_%": float(100 * np.mean((y >= p10) & (y <= p90))),
        "avg_width": float(np.mean(p90 - p10)),
    })

    out = test[["StockCode", "Date", "target_date", "y"]].copy()
    out["horizon"] = h
    out["pred_point"], out["p10"], out["p50"], out["p90"] = pred_point, p10, p50, p90
    out.to_parquet(PROC / f"predictions_h{h}.parquet", index=False)

    # paired t-test vs paper baseline (1-day only, same test rows)
    if h == 1:
        base = pd.read_parquet(PROC / "baseline_preds.parquet")
        m = out.merge(base[["StockCode", "Date", "pred_baseline"]],
                      on=["StockCode", "Date"])
        e_base = np.abs(m["y"] - m["pred_baseline"])
        e_prop = np.abs(m["y"] - m["pred_point"])
        t, p = stats.ttest_rel(e_base, e_prop)
        print(f"Paired t-test baseline vs proposed (|error|): t={t:.3f}, p={p:.4g}")

# ---------- Summary ----------
base_metrics = json.load(open(PROC / "baseline_metrics.json"))
summary = {"h1 baseline (paper)": base_metrics["LightGBM baseline"], **all_scores}
table = pd.DataFrame(summary).T.round(3)
print("\n=== Point forecast results ===")
print(table)
print("\n=== Range forecast results (target coverage = 80%) ===")
print(pd.DataFrame(range_rows).round(3).to_string(index=False))

json.dump(best_params_all, open(MODELS / "best_params.json", "w"), indent=2)
json.dump(summary, open(PROC / "proposed_metrics.json", "w"), indent=2)
json.dump(range_rows, open(PROC / "range_metrics.json", "w"), indent=2)
print("\nSaved 12 models in models/, predictions_h*.parquet and metrics JSON files.")