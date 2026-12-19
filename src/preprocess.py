import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "raw" / "online_retail_II.xlsx"
OUT = BASE / "data" / "processed" / "daily_sales.parquet"
OUT.parent.mkdir(parents=True, exist_ok=True)

U_MIN, D_MIN = 1000, 150

print("Loading Excel file (1-3 minutes)...")
sheets = pd.read_excel(RAW, sheet_name=None)
df = pd.concat(sheets.values(), ignore_index=True)
df = df.rename(columns={"Invoice": "InvoiceNo", "Price": "UnitPrice",
                        "Customer ID": "CustomerID"})
print("Raw rows:", len(df))

df["InvoiceNo"] = df["InvoiceNo"].astype(str)
df["StockCode"] = df["StockCode"].astype(str).str.upper().str.strip()

df = df[~df["InvoiceNo"].str.startswith("C")]
df = df[df["Quantity"] > 0]
df = df[df["UnitPrice"] > 0]
df = df.dropna(subset=["CustomerID"])
df = df[df["StockCode"].str.match(r"^\d{5}")]
print("After cleaning:", len(df))

df["Date"] = pd.to_datetime(df["InvoiceDate"]).dt.normalize()
daily = (df.groupby(["StockCode", "Date"])
           .agg(Quantity=("Quantity", "sum"), UnitPrice=("UnitPrice", "mean"))
           .reset_index())

stats = daily.groupby("StockCode").agg(units=("Quantity", "sum"),
                                       days=("Date", "nunique"))
keep = stats[(stats["units"] >= U_MIN) & (stats["days"] >= D_MIN)].index
daily = daily[daily["StockCode"].isin(keep)]
print("Products kept:", len(keep))

q = daily.groupby("StockCode")["Quantity"]
q1, q3 = q.transform(lambda s: s.quantile(0.25)), q.transform(lambda s: s.quantile(0.75))
iqr = q3 - q1
daily = daily[(daily["Quantity"] >= q1 - 1.5 * iqr) &
              (daily["Quantity"] <= q3 + 1.5 * iqr)]

daily = daily.sort_values(["StockCode", "Date"]).reset_index(drop=True)
daily.to_parquet(OUT, index=False)

print("\nFinal rows:", len(daily))
print("Products:", daily["StockCode"].nunique())
print("Date range:", daily["Date"].min().date(), "to", daily["Date"].max().date())
print(daily.head())