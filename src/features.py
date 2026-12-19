import json
import numpy as np
import pandas as pd
import holidays
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
IN = BASE / "data" / "processed" / "daily_sales.parquet"
OUT_DIR = BASE / "data" / "processed"

N_PRODUCTS = 150
HORIZONS = [1, 7, 28]
EPS = 1e-6

# ---------------- 1. Load and select top products ----------------
daily = pd.read_parquet(IN)
top = daily.groupby("StockCode")["Quantity"].sum().nlargest(N_PRODUCTS).index
daily = daily[daily["StockCode"].isin(top)]
print("Products selected:", daily["StockCode"].nunique())

# ---------------- 2. Full daily calendar per product ----------------
frames = []
for sku, g in daily.groupby("StockCode"):
    g = g.set_index("Date").sort_index()
    idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
    g = g.reindex(idx)
    g["StockCode"] = sku
    g["Quantity"] = g["Quantity"].fillna(0)
    g["UnitPrice"] = g["UnitPrice"].ffill()      # last known price (past only)
    g.index.name = "Date"
    frames.append(g.reset_index())
cal = pd.concat(frames, ignore_index=True)
cal["sku_id"] = cal["StockCode"].astype("category").cat.codes
print("Calendar rows (with zero-sales days):", len(cal))

# ---------------- 3. Features at forecast origin t ----------------
def origin_features(g):
    g = g.sort_values("Date").copy()
    y = g["Quantity"]
    for k in [0, 1, 6, 13, 27]:
        g[f"lag_{k}"] = y.shift(k)
    for w in [3, 7, 14, 28]:
        r = y.rolling(w)
        g[f"roll_mean_{w}"] = r.mean()
        g[f"roll_std_{w}"] = r.std()
        g[f"roll_min_{w}"] = r.min()
        g[f"roll_max_{w}"] = r.max()
    # derived (backward-looking only)
    g["demand_to_roll_ratio"] = g["lag_0"] / (g["roll_mean_7"] + EPS)
    g["coef_variation"] = g["roll_std_7"] / (g["roll_mean_7"] + EPS)
    g["week_over_week"] = (g["lag_0"] - g["lag_6"]) / (g["lag_6"] + 1)
    g["trend_indicator"] = (g["roll_mean_7"] > g["roll_mean_28"]).astype(int)
    # price: past-only (proposed) vs leaky (paper baseline)
    g["price_now"] = g["UnitPrice"]
    g["price_hist_mean"] = g["price_now"].expanding().mean()
    g["price_relative"] = g["price_now"] / g["price_hist_mean"]
    g["price_relative_leaky"] = g["price_now"] / g["price_now"].mean()
    return g

feats = pd.concat([origin_features(g) for _, g in cal.groupby("StockCode")],
                  ignore_index=True)

# ---------------- 4. Calendar features of the TARGET date ----------------
uk = holidays.UK(years=range(2009, 2013))
hol = pd.DatetimeIndex(sorted(pd.to_datetime(list(uk.keys()))))

def calendar_features(dates):
    d = pd.DataFrame(index=dates.index)
    d["day_of_week"] = dates.dt.dayofweek
    d["day_of_month"] = dates.dt.day
    d["month"] = dates.dt.month
    d["quarter"] = dates.dt.quarter
    d["week_of_year"] = dates.dt.isocalendar().week.astype(int)
    d["is_weekend"] = (d["day_of_week"] >= 5).astype(int)
    d["is_month_start"] = dates.dt.is_month_start.astype(int)
    d["is_month_end"] = dates.dt.is_month_end.astype(int)
    d["days_to_month_end"] = dates.dt.days_in_month - dates.dt.day
    d["dow_sin"] = np.sin(2 * np.pi * d["day_of_week"] / 7)
    d["dow_cos"] = np.cos(2 * np.pi * d["day_of_week"] / 7)
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12)
    # holiday / season features (NEW in proposed system)
    d["is_holiday"] = dates.isin(hol).astype(int)
    nxt = np.clip(hol.searchsorted(dates.values, side="left"), 0, len(hol) - 1)
    prv = np.clip(hol.searchsorted(dates.values, side="right") - 1, 0, len(hol) - 1)
    dv = dates.values
    to_next = (hol[nxt].values - dv) / np.timedelta64(1, "D")
    since_prev = (dv - hol[prv].values) / np.timedelta64(1, "D")
    d["days_to_next_holiday"] = np.clip(to_next, 0, 60)
    d["days_since_holiday"] = np.clip(since_prev, 0, 60)
    xm = pd.to_datetime(dates.dt.year.astype(str) + "-12-25")
    xm_next = pd.to_datetime((dates.dt.year + 1).astype(str) + "-12-25")
    xm = xm.where(dates <= xm, xm_next)
    d["days_to_christmas"] = (xm - dates).dt.days
    d["is_christmas_season"] = dates.dt.month.isin([10, 11, 12]).astype(int)
    d["in_shutdown"] = (((dates.dt.month == 12) & (dates.dt.day >= 24)) |
                        ((dates.dt.month == 1) & (dates.dt.day <= 3))).astype(int)
    return d

# ---------------- 5. Feature groups (used for baseline + ablation) ----------------
GROUPS = {
    "temporal": ["day_of_week", "day_of_month", "month", "quarter", "week_of_year",
                 "is_weekend", "is_month_start", "is_month_end", "days_to_month_end",
                 "dow_sin", "dow_cos", "month_sin", "month_cos"],
    "holiday": ["is_holiday", "days_to_next_holiday", "days_since_holiday",
                "days_to_christmas", "is_christmas_season", "in_shutdown"],
    "lag": [f"lag_{k}" for k in [0, 1, 6, 13, 27]],
    "rolling": [f"roll_{s}_{w}" for w in [3, 7, 14, 28]
                for s in ["mean", "std", "min", "max"]],
    "derived": ["demand_to_roll_ratio", "coef_variation", "week_over_week",
                "trend_indicator"],
    "price": ["price_now", "price_relative"],
    "price_leaky": ["price_relative_leaky"],
    "categorical": ["sku_id"],
}
with open(OUT_DIR / "feature_groups.json", "w") as f:
    json.dump(GROUPS, f, indent=2)
all_feats = [c for cols in GROUPS.values() for c in cols]

# ---------------- 6. One table per horizon ----------------
check = cal[["StockCode", "Date", "Quantity"]].rename(
    columns={"Date": "target_date", "Quantity": "q_check"})

for h in HORIZONS:
    d = feats.copy()
    d["target_date"] = d["Date"] + pd.Timedelta(days=h)
    d["y"] = d.groupby("StockCode")["Quantity"].shift(-h)
    d = pd.concat([d, calendar_features(d["target_date"])], axis=1)
    d = d.dropna(subset=all_feats + ["y"]).reset_index(drop=True)

    # leakage check: target must equal the real quantity on target_date
    m = d.merge(check, on=["StockCode", "target_date"], how="left")
    assert len(m) == len(d) and (m["y"].values == m["q_check"].values).all()

    cols = ["StockCode", "Date", "target_date", "y"] + all_feats
    d[cols].to_parquet(OUT_DIR / f"features_h{h}.parquet", index=False)
    print(f"h={h:>2}: rows={len(d):,}  features={len(all_feats)}  "
          f"zero-demand share={(d['y']==0).mean():.1%}")

print("\nSaved features_h1/h7/h28.parquet and feature_groups.json")