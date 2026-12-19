import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
PROC = BASE / "data" / "processed"
MODELS = BASE / "models"
FIG = BASE / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

groups = json.load(open(PROC / "feature_groups.json"))
FEATURES = (groups["temporal"] + groups["holiday"] + groups["lag"]
            + groups["rolling"] + groups["derived"] + groups["price"]
            + groups["categorical"])

d1 = pd.read_parquet(PROC / "features_h1.parquet", columns=["Date"])
dates = np.sort(d1["Date"].unique())
CUT = dates[int(len(dates) * 0.8)]


def explain_row(row, k=5):
    s = pd.Series({c: row[f"shap_{c}"] for c in FEATURES})
    top = s.reindex(s.abs().sort_values(ascending=False).index).head(k)
    lines = [f"  {c:<22} value={row[f'val_{c}']:>8.2f}   effect={v:+7.1f}"
             for c, v in top.items()]
    return "\n".join(lines)


imp_all = {}
for h in [1, 7, 28]:
    d = pd.read_parquet(PROC / f"features_h{h}.parquet")
    d = d.sort_values(["Date", "StockCode"]).reset_index(drop=True)
    test = d[d["Date"] >= CUT].reset_index(drop=True)
    X = test[FEATURES]

    model = lgb.Booster(model_file=str(MODELS / f"point_h{h}.txt"))
    contrib = model.predict(X, pred_contrib=True)      # exact TreeSHAP
    sv, base = contrib[:, :-1], contrib[:, -1]
    raw = model.predict(X)
    gap = np.abs(sv.sum(axis=1) + base - raw).max()
    print(f"h={h}: rows={len(test):,}  base value={base[0]:.2f}  "
          f"max |base+sum(SHAP)-prediction| = {gap:.2e}")

    out = test[["StockCode", "Date", "target_date", "y"]].reset_index(drop=True)
    out["pred_raw"] = raw
    out["base_value"] = base
    shap_df = pd.DataFrame(sv, columns=[f"shap_{c}" for c in FEATURES])
    val_df = X.reset_index(drop=True).add_prefix("val_")
    full = pd.concat([out, shap_df, val_df], axis=1)
    full.to_parquet(PROC / f"shap_h{h}.parquet", index=False)

    imp = pd.Series(np.abs(sv).mean(axis=0), index=FEATURES).sort_values(ascending=False)
    imp_all[f"h{h}"] = imp

    top = imp.head(15)[::-1]
    plt.figure(figsize=(7, 5))
    plt.barh(top.index, top.values, color="#4C78A8")
    plt.xlabel("Mean |SHAP value| (units of demand)")
    plt.title(f"Global feature importance, {h}-day horizon")
    plt.tight_layout()
    plt.savefig(FIG / f"shap_importance_h{h}.png", dpi=150)
    plt.close()

    if h == 1:
        i = int(np.argmax(raw))
        r = full.iloc[i]
        print(f"\nExample explanation (largest 1-day forecast in test set):")
        print(f"  SKU {r['StockCode']}, forecast for {pd.Timestamp(r['target_date']).date()}, "
              f"actual={r['y']:.0f}, forecast={r['pred_raw']:.1f}, base={r['base_value']:.1f}")
        print(explain_row(r))

print("\n=== Top 10 features by mean |SHAP| ===")
tab = pd.DataFrame({k: v.head(10).round(2) for k, v in imp_all.items()}) \
    if False else pd.concat({k: v.head(10).reset_index() for k, v in imp_all.items()}, axis=1)
print(tab.to_string())
print("\nSaved shap_h1/h7/h28.parquet and reports/figures/shap_importance_h*.png")