import sqlite3
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
DB = BASE / "data" / "forecast.db"
APP = str(BASE / "app" / "app.py")
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    tail = f"  ({detail})" if detail else ""
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{tail}")


con = sqlite3.connect(DB)


def one(sql):
    return con.execute(sql).fetchone()[0]


# ------------------------------------------------------------------
print("=== Database checks ===")
check("foreign keys consistent", len(con.execute("PRAGMA foreign_key_check").fetchall()) == 0)
check("150 products", one("SELECT COUNT(*) FROM products") == 150)
check("no missing forecast values",
      one("SELECT COUNT(*) FROM forecasts WHERE pred_point IS NULL OR p50 IS NULL "
          "OR p90 IS NULL OR pred_raw IS NULL OR base_value IS NULL") == 0)
check("no negative forecasts",
      one("SELECT COUNT(*) FROM forecasts WHERE pred_point < 0 OR p50 < 0 OR p90 < 0") == 0)
check("p50 <= p90 everywhere",
      one("SELECT COUNT(*) FROM forecasts WHERE p50 > p90 + 1e-9") == 0)
check("target date = origin date + horizon",
      one("SELECT COUNT(*) FROM forecasts WHERE "
          "ROUND(julianday(target_date) - julianday(origin_date)) <> horizon") == 0)
check("LEAKAGE: all forecasts originate in the test period (>= 2011-07-19)",
      one("SELECT MIN(origin_date) FROM forecasts") >= "2011-07-19",
      one("SELECT MIN(origin_date) FROM forecasts"))
check("every forecast has exactly 5 SHAP drivers",
      one("SELECT COUNT(*) FROM (SELECT 1 FROM forecast_drivers "
          "GROUP BY stock_code, origin_date, horizon HAVING COUNT(*) <> 5)") == 0)
check("explained forecast equals displayed forecast",
      one("SELECT COUNT(*) FROM forecasts WHERE "
          "ABS(pred_point - MAX(pred_raw, 0)) > 1e-6") == 0)
check("7 model_metrics rows and 10 ablation rows",
      one("SELECT COUNT(*) FROM model_metrics") == 7 and one("SELECT COUNT(*) FROM ablation") == 10)

m = pd.read_sql_query("SELECT * FROM model_metrics", con)
better = all(
    m[(m.horizon == h) & (m.model == "proposed")].rmse.iloc[0]
    < m[(m.horizon == h) & (m.model == "MovingAvg7")].rmse.iloc[0] for h in (1, 7, 28))
check("proposed model beats 7-day moving average at every horizon", better)

# ------------------------------------------------------------------
print("\n=== Dashboard smoke test (runs every page without a browser) ===")
try:
    from streamlit.testing.v1 import AppTest
except Exception as e:
    check("Streamlit testing module available", False, str(e))
    AppTest = None

if AppTest is not None:
    def err_text(at):
        return "; ".join(str(e.value)[:90] for e in at.exception)

    def new_app(page):
        at = AppTest.from_file(APP, default_timeout=120).run()
        at.sidebar.radio[0].set_value(page).run()
        return at

    def scenario(label, page, actions=()):
        try:
            at = new_app(page)
            for kind, key, val in actions:
                getattr(at, kind)(key=key).set_value(val)
                at.run()
            check(label, len(at.exception) == 0, err_text(at))
        except Exception as e:
            check(label, False, f"{type(e).__name__}: {e}")

    scenario("Overview page", "Overview")
    scenario("Performance page", "Performance")
    scenario("Forecast page (default)", "Forecast")
    for h in (7, 28):
        try:
            at = new_app("Forecast")
            hr = [r for r in at.radio if r.label == "Forecast horizon"][0]
            hr.set_value(h).run()
            check(f"Forecast page, {h}-day horizon", len(at.exception) == 0, err_text(at))
        except Exception as e:
            check(f"Forecast page, {h}-day horizon", False, str(e))
    for h in (1, 7, 28):
        scenario(f"Explain page, {h}-day horizon", "Explain", [("radio", "ex_h", h)])
    scenario("Reorder: default", "Reorder")
    scenario("Reorder: zero stock", "Reorder", [("number_input", "ro_stock", 0)])
    scenario("Reorder: huge stock", "Reorder", [("number_input", "ro_stock", 100000)])
    scenario("Reorder: lead time 1 day", "Reorder", [("number_input", "ro_lead", 1)])
    scenario("Reorder: lead time 60 days", "Reorder", [("number_input", "ro_lead", 60)])
    scenario("Reorder: standard service level", "Reorder",
             [("radio", "ro_service", "Standard (forecast only)")])

    # product sweep: slowest and fastest sellers (or all 150 with --all)
    tot = pd.read_sql_query("SELECT stock_code, SUM(quantity) AS q FROM sales_daily "
                            "GROUP BY stock_code ORDER BY q", con)
    codes = (tot["stock_code"].tolist() if "--all" in sys.argv
             else tot["stock_code"].head(5).tolist() + tot["stock_code"].tail(5).tolist())
    for page in ["Forecast", "Explain", "Reorder"]:
        try:
            at = new_app(page)
            bad = []
            for c in codes:
                at.selectbox[0].set_value(c).run()
                if len(at.exception):
                    bad.append(f"{c}: {err_text(at)}")
            check(f"{page} page, {len(codes)} products", not bad, "; ".join(bad[:3]))
        except Exception as e:
            check(f"{page} page, product sweep", False, str(e))

# ------------------------------------------------------------------
passed = sum(results)
print(f"\n{passed} of {len(results)} checks passed")
sys.exit(0 if passed == len(results) else 1)