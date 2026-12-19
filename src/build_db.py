import json
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
PROC = BASE / "data" / "processed"
RAW = BASE / "data" / "raw" / "online_retail_II.xlsx"
DB = BASE / "data" / "forecast.db"
N_PRODUCTS, TOP_K = 150, 5

if DB.exists():
    DB.unlink()
con = sqlite3.connect(DB)
con.execute("PRAGMA foreign_keys = ON")

con.executescript("""
CREATE TABLE products (
    stock_code  TEXT PRIMARY KEY,
    sku_id      INTEGER NOT NULL UNIQUE,
    description TEXT NOT NULL
);
CREATE TABLE sales_daily (
    stock_code TEXT NOT NULL REFERENCES products(stock_code),
    date       TEXT NOT NULL,
    quantity   REAL NOT NULL,
    unit_price REAL,
    PRIMARY KEY (stock_code, date)
);
CREATE TABLE forecasts (
    stock_code  TEXT NOT NULL REFERENCES products(stock_code),
    origin_date TEXT NOT NULL,
    target_date TEXT NOT NULL,
    horizon     INTEGER NOT NULL CHECK (horizon IN (1, 7, 28)),
    actual      REAL,
    pred_point  REAL NOT NULL,
    p50         REAL NOT NULL,
    p90         REAL NOT NULL,
    base_value  REAL NOT NULL,
    pred_raw    REAL NOT NULL,
    PRIMARY KEY (stock_code, origin_date, horizon)
);
CREATE TABLE forecast_drivers (
    stock_code    TEXT NOT NULL,
    origin_date   TEXT NOT NULL,
    horizon       INTEGER NOT NULL,
    rank          INTEGER NOT NULL,
    feature       TEXT NOT NULL,
    feature_value REAL,
    shap_value    REAL NOT NULL,
    PRIMARY KEY (stock_code, origin_date, horizon, rank),
    FOREIGN KEY (stock_code, origin_date, horizon)
        REFERENCES forecasts(stock_code, origin_date, horizon)
);
CREATE TABLE feature_importance (
    horizon INTEGER NOT NULL, feature TEXT NOT NULL, mean_abs_shap REAL NOT NULL,
    PRIMARY KEY (horizon, feature)
);
CREATE TABLE model_metrics (
    horizon INTEGER NOT NULL, model TEXT NOT NULL,
    rmse REAL, mae REAL, r2 REAL, wape REAL, mase REAL,
    PRIMARY KEY (horizon, model)
);
CREATE TABLE ablation (
    config TEXT PRIMARY KEY, n_features INTEGER,
    rmse REAL, mae REAL, r2 REAL, rmse_novdec REAL, dmae_vs_a REAL
);
CREATE TABLE reorder_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    stock_code      TEXT NOT NULL REFERENCES products(stock_code),
    horizon         INTEGER NOT NULL,
    on_hand         REAL NOT NULL,
    lead_time_days  INTEGER NOT NULL,
    service_level   TEXT NOT NULL,
    expected_demand REAL NOT NULL,
    safety_stock    REAL NOT NULL,
    suggested_order REAL NOT NULL
);
CREATE INDEX idx_forecasts_target ON forecasts(stock_code, horizon, target_date);
""")

def put(df, table):
    df.to_sql(table, con, if_exists="append", index=False)
    print(f"  loaded {table:<20}{len(df):>9,} rows")

# ---------- products ----------
daily = pd.read_parquet(PROC / "daily_sales.parquet")
top = daily.groupby("StockCode")["Quantity"].sum().nlargest(N_PRODUCTS).index
daily = daily[daily["StockCode"].isin(top)]
codes = sorted(top)

sku_map = (pd.read_parquet(PROC / "features_h1.parquet", columns=["StockCode", "sku_id"])
           .drop_duplicates())
products = pd.DataFrame({"stock_code": codes})
products = products.merge(sku_map.rename(columns={"StockCode": "stock_code"}),
                          on="stock_code", how="left")

try:
    print("Reading product names from Excel (1-3 minutes)...")
    sheets = pd.read_excel(RAW, sheet_name=None, usecols=["StockCode", "Description"])
    names = pd.concat(sheets.values(), ignore_index=True)
    names["StockCode"] = names["StockCode"].astype(str).str.upper().str.strip()
    names = names[names["StockCode"].isin(codes)].dropna(subset=["Description"])
    names["Description"] = names["Description"].astype(str).str.strip()
    desc = names.groupby("StockCode")["Description"].agg(lambda s: s.value_counts().idxmax())
except Exception as e:
    print("Could not read product names:", e)
    desc = pd.Series(dtype=str)
products["description"] = [desc.get(c, f"Product {c}") for c in products["stock_code"]]
products["sku_id"] = products["sku_id"].astype(int)
put(products, "products")

# ---------- sales_daily (full calendar, zero-sales days filled) ----------
frames = []
for sku, g in daily.groupby("StockCode"):
    g = g.set_index("Date").sort_index()
    g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="D"))
    g["StockCode"] = sku
    g["Quantity"] = g["Quantity"].fillna(0)
    g["UnitPrice"] = g["UnitPrice"].ffill()
    g.index.name = "Date"
    frames.append(g.reset_index())
sales = pd.concat(frames, ignore_index=True)
put(pd.DataFrame({
    "stock_code": sales["StockCode"].astype(str),
    "date": sales["Date"].dt.strftime("%Y-%m-%d"),
    "quantity": sales["Quantity"].astype(float),
    "unit_price": sales["UnitPrice"].astype(float)}), "sales_daily")

# ---------- forecasts, drivers, importance ----------
fc_parts, drv_parts, imp_parts = [], [], []
for h in [1, 7, 28]:
    pred = pd.read_parquet(PROC / f"predictions_h{h}.parquet")
    shp = pd.read_parquet(PROC / f"shap_h{h}.parquet")
    feats = [c[5:] for c in shp.columns if c.startswith("shap_")]

    f = pred.merge(shp[["StockCode", "Date", "pred_raw", "base_value"]],
                   on=["StockCode", "Date"], how="inner")
    assert len(f) == len(pred) == len(shp)
    fc_parts.append(pd.DataFrame({
        "stock_code": f["StockCode"].astype(str),
        "origin_date": f["Date"].dt.strftime("%Y-%m-%d"),
        "target_date": f["target_date"].dt.strftime("%Y-%m-%d"),
        "horizon": h, "actual": f["y"], "pred_point": f["pred_point"],
        "p50": f["p50"], "p90": f["p90"],
        "base_value": f["base_value"], "pred_raw": f["pred_raw"]}))

    S = shp[[f"shap_{c}" for c in feats]].to_numpy(dtype=float)
    V = shp[[f"val_{c}" for c in feats]].to_numpy(dtype=float)
    order = np.argsort(-np.abs(S), axis=1)[:, :TOP_K]
    ri, fe = np.arange(len(S)), np.array(feats)
    codes_h = shp["StockCode"].astype(str).to_numpy()
    dates_h = shp["Date"].dt.strftime("%Y-%m-%d").to_numpy()
    for r in range(TOP_K):
        j = order[:, r]
        drv_parts.append(pd.DataFrame({
            "stock_code": codes_h, "origin_date": dates_h, "horizon": h,
            "rank": r + 1, "feature": fe[j],
            "feature_value": V[ri, j], "shap_value": S[ri, j]}))
    imp_parts.append(pd.DataFrame({
        "horizon": h, "feature": feats,
        "mean_abs_shap": np.abs(S).mean(axis=0)}))

put(pd.concat(fc_parts, ignore_index=True), "forecasts")
put(pd.concat(drv_parts, ignore_index=True), "forecast_drivers")
put(pd.concat(imp_parts, ignore_index=True), "feature_importance")

# ---------- metrics and ablation ----------
pm = json.load(open(PROC / "proposed_metrics.json"))
rows = []
for k, v in pm.items():
    hz, model = k.split(" ", 1)
    rows.append({"horizon": int(hz[1:]), "model": model, "rmse": v["RMSE"],
                 "mae": v["MAE"], "r2": v["R2"], "wape": v["WAPE"], "mase": v["MASE"]})
put(pd.DataFrame(rows), "model_metrics")

ab = pd.read_csv(PROC / "ablation.csv")
put(ab.rename(columns={"config": "config", "n_feat": "n_features", "RMSE": "rmse",
                       "MAE": "mae", "R2": "r2", "RMSE_NovDec": "rmse_novdec",
                       "dMAE_vs_A": "dmae_vs_a"}).drop(columns=["p_vs_A"]), "ablation")

con.commit()

# ---------- checks ----------
bad = con.execute("PRAGMA foreign_key_check").fetchall()
print("\nForeign key violations:", len(bad))
print(f"Database size: {DB.stat().st_size / 1e6:.1f} MB")

q = """
SELECT p.description AS product, f.target_date, f.actual,
       ROUND(f.pred_point, 1) AS forecast, ROUND(f.p90, 1) AS p90,
       d.rank, d.feature, ROUND(d.shap_value, 1) AS effect
FROM forecasts f
JOIN products p ON p.stock_code = f.stock_code
JOIN forecast_drivers d ON d.stock_code = f.stock_code
     AND d.origin_date = f.origin_date AND d.horizon = f.horizon
WHERE f.horizon = 1 AND f.stock_code = '85099B' AND f.origin_date = '2011-11-07'
ORDER BY d.rank
"""
print("\nSample query (the Step 7 example, read back from SQL):")
print(pd.read_sql_query(q, con).to_string(index=False))
con.close()