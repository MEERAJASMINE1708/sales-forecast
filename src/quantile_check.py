import numpy as np
import pandas as pd
from pathlib import Path

PROC = Path(__file__).resolve().parent.parent / "data" / "processed"
rows = []
for h in [1, 7, 28]:
    p = pd.read_parquet(PROC / f"predictions_h{h}.parquet")
    y = p["y"].values
    nz = y > 0
    rows.append({
        "horizon": h,
        "zero_demand_%": 100 * np.mean(y == 0),
        "p10_is_zero_%": 100 * np.mean(p["p10"].values == 0),
        "P(y<=p10)_% (want 10)": 100 * np.mean(y <= p["p10"].values),
        "P(y<=p50)_% (want 50)": 100 * np.mean(y <= p["p50"].values),
        "P(y<=p90)_% (want 90)": 100 * np.mean(y <= p["p90"].values),
        "P(y<=p90 | y>0)_%": 100 * np.mean(y[nz] <= p["p90"].values[nz]),
        "mean_demand": y.mean(),
        "mean_p90": p["p90"].mean(),
    })
pd.set_option("display.width", 220)
print(pd.DataFrame(rows).round(1).to_string(index=False))