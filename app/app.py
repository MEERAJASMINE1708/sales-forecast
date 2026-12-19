import sqlite3
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DB = Path(__file__).resolve().parent.parent / "data" / "forecast.db"

st.set_page_config(page_title="Sales Forecast Dashboard", layout="wide")


@st.cache_data(show_spinner=False)
def query(sql, params=()):
    con = sqlite3.connect(DB)
    try:
        return pd.read_sql_query(sql, con, params=params)
    finally:
        con.close()


def show_chart(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:                       # older Streamlit versions
        st.plotly_chart(fig, use_container_width=True)


# ====================================================================
# Page 1: Overview
# ====================================================================
def page_overview():
    st.title("Retail Demand Forecasting Dashboard")
    st.caption("Explainable 1-, 7- and 28-day forecasts for the 150 best-selling "
               "products of a UK online retailer (UCI Online Retail II).")

    metrics = query("SELECT * FROM model_metrics")
    prop = metrics[metrics["model"] == "proposed"].set_index("horizon")
    ma = metrics[metrics["model"] == "MovingAvg7"].set_index("horizon")
    n_prod = int(query("SELECT COUNT(*) AS n FROM products")["n"][0])
    n_fc = int(query("SELECT COUNT(*) AS n FROM forecasts")["n"][0])
    span = query("SELECT MIN(origin_date) AS d0, MAX(origin_date) AS d1 "
                 "FROM forecasts WHERE horizon = 1").iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Products", n_prod)
    c2.metric("Forecasts evaluated", f"{n_fc:,}")
    c3.metric("1-day RMSE", f"{prop.loc[1, 'rmse']:.1f}",
              delta=f"{prop.loc[1, 'rmse'] - ma.loc[1, 'rmse']:.1f} vs 7-day moving average",
              delta_color="inverse")
    c4.metric("1-day R²", f"{prop.loc[1, 'r2']:.3f}",
              delta=f"{prop.loc[1, 'r2'] - ma.loc[1, 'r2']:+.3f} vs 7-day moving average")
    st.caption(f"Test period: forecasts made from {span['d0']} to {span['d1']}. "
               "The models were trained only on earlier data.")

    st.subheader("Accuracy by forecast horizon")
    tbl = pd.DataFrame({
        "Horizon (days)": prop.index,
        "Proposed RMSE": prop["rmse"].round(2).values,
        "7-day moving avg RMSE": ma["rmse"].reindex(prop.index).round(2).values,
        "Improvement %": ((ma["rmse"] - prop["rmse"]) / ma["rmse"] * 100)
                         .reindex(prop.index).round(1).values,
        "Proposed R²": prop["r2"].round(3).values,
        "Proposed MASE": prop["mase"].round(3).values,
    })
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(tbl, hide_index=True)
        st.caption("RMSE: lower is better. MASE below 1 means better than "
                   "'repeat yesterday'.")
    with right:
        labels = [f"{h}-day" for h in prop.index]
        fig = go.Figure()
        fig.add_bar(name="Proposed", x=labels, y=prop["rmse"].values)
        fig.add_bar(name="7-day moving average", x=labels,
                    y=ma["rmse"].reindex(prop.index).values)
        fig.update_layout(barmode="group", height=280, yaxis_title="RMSE",
                          margin=dict(l=10, r=10, t=10, b=10),
                          legend=dict(orientation="h", y=1.15))
        show_chart(fig)

    st.subheader("Total demand across all products: actual vs forecast")
    h = st.radio("Forecast horizon", [1, 7, 28], horizontal=True,
                 format_func=lambda x: f"{x}-day ahead", key="ov_h")
    smooth = st.checkbox("Smooth with 7-day average (easier to read)", value=True,
                         key="ov_smooth")
    tot = query("SELECT target_date, SUM(actual) AS actual, SUM(pred_point) AS forecast "
                "FROM forecasts WHERE horizon = ? GROUP BY target_date "
                "ORDER BY target_date", (h,))
    tot["target_date"] = pd.to_datetime(tot["target_date"])
    if smooth:
        tot[["actual", "forecast"]] = tot[["actual", "forecast"]].rolling(7, min_periods=1).mean()
    fig = go.Figure()
    fig.add_scatter(x=tot["target_date"], y=tot["actual"], mode="lines",
                    name="Actual", line=dict(color="#9AA0A6", width=2))
    fig.add_scatter(x=tot["target_date"], y=tot["forecast"], mode="lines",
                    name="Forecast", line=dict(color="#1f77b4", width=2))
    fig.update_layout(height=340, yaxis_title="Units per day (all products)",
                      margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.1))
    show_chart(fig)

    st.info("About 39% of product-days have zero sales, so single-product forecasts "
            "are inherently uncertain. Use the p90 'upper planning level' on the "
            "Forecast page for safety stock rather than the point forecast alone.")


# ====================================================================
# Page 2: Forecast
# ====================================================================
def page_forecast():
    st.title("Product forecast")
    prods = query("SELECT stock_code, description FROM products ORDER BY description")
    label = dict(zip(prods["stock_code"],
                     prods["description"] + " (" + prods["stock_code"] + ")"))

    c1, c2, c3 = st.columns([3, 2, 2])
    code = c1.selectbox("Product", prods["stock_code"], format_func=lambda c: label[c])
    h = c2.radio("Forecast horizon", [1, 7, 28], horizontal=True,
                 format_func=lambda x: f"{x}-day ahead")
    smooth = c3.checkbox("Smooth with 7-day average", value=False)

    fc = query("SELECT origin_date, target_date, actual, pred_point, p50, p90 "
               "FROM forecasts WHERE stock_code = ? AND horizon = ? "
               "ORDER BY target_date", (code, h))
    if fc.empty:
        st.warning("No forecasts available for this product and horizon.")
        return
    hist = query("SELECT date, quantity FROM sales_daily WHERE stock_code = ? "
                 "ORDER BY date", (code,))
    fc["target_date"] = pd.to_datetime(fc["target_date"])
    hist["date"] = pd.to_datetime(hist["date"])

    start = fc["target_date"].min() - pd.Timedelta(days=90)
    plot_fc = fc.copy()
    plot_hist = hist.copy()
    if smooth:
        plot_hist["quantity"] = plot_hist["quantity"].rolling(7, min_periods=1).mean()
        for col in ["pred_point", "p90"]:
            plot_fc[col] = plot_fc[col].rolling(7, min_periods=1).mean()
    plot_hist = plot_hist[plot_hist["date"] >= start]

    fig = go.Figure()
    fig.add_vrect(x0=fc["target_date"].min(), x1=fc["target_date"].max(),
                  fillcolor="lightgray", opacity=0.15, line_width=0)
    fig.add_scatter(x=plot_hist["date"], y=plot_hist["quantity"], mode="lines",
                    name="Actual demand", line=dict(color="#9AA0A6", width=1.5))
    fig.add_scatter(x=plot_fc["target_date"], y=plot_fc["pred_point"], mode="lines",
                    name="Forecast", line=dict(color="#1f77b4", width=2))
    fig.add_scatter(x=plot_fc["target_date"], y=plot_fc["p90"], mode="lines",
                    name="Upper planning level (p90)",
                    line=dict(color="#e67e22", width=1.5, dash="dash"))
    fig.update_layout(height=420, yaxis_title="Units per day",
                      margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.1))
    show_chart(fig)
    st.caption(f"Shaded area = forecast period, never seen during training. "
               f"Each point is a forecast made {h} day(s) earlier.")

    last = fc.iloc[-1]
    mae = (fc["pred_point"] - fc["actual"]).abs().mean()
    cover = 100 * (fc["actual"] <= fc["p90"]).mean()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Latest forecast (for {last['target_date'].date()})",
              f"{last['pred_point']:.0f} units")
    m2.metric("Upper planning level (p90)", f"{last['p90']:.0f} units")
    m3.metric("Average error (MAE)", f"{mae:.1f} units",
              help=f"Average daily demand in the test period: {fc['actual'].mean():.1f} units")
    m4.metric("Demand stayed below p90", f"{cover:.0f}% of days")

    st.subheader("Recent forecasts")
    recent = fc.tail(14).iloc[::-1].copy()
    recent["target_date"] = recent["target_date"].dt.strftime("%Y-%m-%d")
    recent["error"] = recent["pred_point"] - recent["actual"]
    recent = recent[["target_date", "actual", "pred_point", "p50", "p90", "error"]]
    recent.columns = ["Date", "Actual", "Forecast", "Median (p50)", "p90", "Error (forecast - actual)"]
    st.dataframe(recent.round(1), hide_index=True)

    with st.expander("All forecasts for this product"):
        allf = fc.copy()
        allf["target_date"] = allf["target_date"].dt.strftime("%Y-%m-%d")
        st.dataframe(allf.round(1), hide_index=True)

# ====================================================================
# Page 3: Explain
# ====================================================================
FIXED_LABELS = {
    "sku_id": "Product identity", "dow_sin": "Day of week", "dow_cos": "Day of week",
    "day_of_week": "Day of week", "is_weekend": "Weekend", "month": "Month",
    "month_sin": "Month", "month_cos": "Month", "quarter": "Quarter",
    "week_of_year": "Week of year", "day_of_month": "Day of month",
    "is_month_start": "Start of month", "is_month_end": "End of month",
    "days_to_month_end": "Days to month end", "is_holiday": "UK bank holiday",
    "days_to_next_holiday": "Days until next bank holiday",
    "days_since_holiday": "Days since last bank holiday",
    "days_to_christmas": "Days until Christmas",
    "is_christmas_season": "Christmas season",
    "in_shutdown": "Christmas shutdown period",
    "price_now": "Current price", "price_relative": "Price vs usual price",
    "coef_variation": "Relative demand volatility",
    "demand_to_roll_ratio": "Latest demand vs 7-day average",
    "week_over_week": "Week-over-week change",
    "trend_indicator": "Short-term trend vs 28-day average",
}
STAT_NAMES = {"mean": "average demand", "std": "demand variability",
              "min": "lowest daily demand", "max": "highest daily demand"}


def feat_label(f):
    parts = f.split("_")
    if f.startswith("roll_") and len(parts) == 3:
        return f"{parts[2]}-day {STAT_NAMES.get(parts[1], parts[1])}"
    if f.startswith("lag_"):
        k = int(parts[1])
        return "Demand on the latest day" if k == 0 else f"Demand {k} days before today"
    return FIXED_LABELS.get(f, f.replace("_", " ").capitalize())


def feat_value(f, v, tdate):
    if f == "sku_id":
        return ""
    if f in ("dow_sin", "dow_cos", "day_of_week", "is_weekend"):
        return tdate.day_name()
    if f in ("month", "month_sin", "month_cos"):
        return tdate.month_name()
    if f.startswith(("roll_", "lag_")):
        return f"{v:.1f} units"
    if f.startswith("is_") or f in ("in_shutdown", "trend_indicator"):
        return "yes" if v >= 0.5 else "no"
    if f.startswith("days_"):
        return f"{int(round(v))} days"
    if f == "price_relative":
        return f"{v:.2f}x usual"
    if f == "price_now":
        return f"£{v:.2f}"
    if f == "week_of_year":
        return f"week {int(v)}"
    if f in ("quarter", "day_of_month"):
        return f"{int(v)}"
    return f"{v:.2f}"


def page_explain():
    st.title("Why this forecast?")
    st.caption("Each forecast is split into contributions from the model's inputs "
               "(SHAP values). The contributions always add up exactly to the forecast.")

    prods = query("SELECT stock_code, description FROM products ORDER BY description")
    label = dict(zip(prods["stock_code"],
                     prods["description"] + " (" + prods["stock_code"] + ")"))
    c1, c2 = st.columns([3, 2])
    code = c1.selectbox("Product", prods["stock_code"], format_func=lambda c: label[c],
                        key="ex_code")
    h = c2.radio("Forecast horizon", [1, 7, 28], horizontal=True,
                 format_func=lambda x: f"{x}-day ahead", key="ex_h")

    fc = query("SELECT origin_date, target_date, actual, pred_point, pred_raw, "
               "base_value FROM forecasts WHERE stock_code = ? AND horizon = ? "
               "ORDER BY target_date", (code, h))
    if fc.empty:
        st.warning("No forecasts for this selection.")
        return

    mode = st.radio("Which forecast?", ["Latest", "Largest miss", "Pick a date"],
                    horizontal=True)
    if mode == "Latest":
        row = fc.iloc[-1]
    elif mode == "Largest miss":
        row = fc.loc[(fc["pred_point"] - fc["actual"]).abs().idxmax()]
    else:
        d = st.selectbox("Date", fc["target_date"].iloc[::-1])
        row = fc[fc["target_date"] == d].iloc[0]

    tdate = pd.Timestamp(row["target_date"])
    drv = query("SELECT feature, feature_value, shap_value FROM forecast_drivers "
                "WHERE stock_code = ? AND origin_date = ? AND horizon = ? ORDER BY rank",
                (code, row["origin_date"], h))

    # merge encodings of the same idea (e.g. dow_sin + day_of_week)
    groups = {}
    for _, r in drv.iterrows():
        lab = feat_label(r["feature"])
        g = groups.setdefault(lab, {"effect": 0.0, "value": ""})
        g["effect"] += r["shap_value"]
        if not g["value"]:
            g["value"] = feat_value(r["feature"], r["feature_value"], tdate)
    items = sorted(groups.items(), key=lambda kv: -abs(kv[1]["effect"]))
    other = row["pred_raw"] - row["base_value"] - sum(g["effect"] for _, g in items)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Forecast", f"{row['pred_point']:.0f} units")
    m2.metric("Actual", f"{row['actual']:.0f} units")
    m3.metric("Error (forecast - actual)", f"{row['pred_point'] - row['actual']:+.0f} units")
    m4.metric("Typical product-day (baseline)", f"{row['base_value']:.1f} units")

    xs = ["Typical day<br>(baseline)"]
    ys = [row["base_value"]]
    measure = ["absolute"]
    for lab, g in items:
        xs.append(lab + (f"<br>{g['value']}" if g["value"] else ""))
        ys.append(g["effect"])
        measure.append("relative")
    xs.append("All other<br>features")
    ys.append(other)
    measure.append("relative")
    xs.append("Forecast")
    ys.append(row["pred_raw"])
    measure.append("total")

    fig = go.Figure(go.Waterfall(
        x=xs, y=ys, measure=measure,
        text=[f"{v:+.1f}" if m == "relative" else f"{v:.1f}" for v, m in zip(ys, measure)],
        textposition="outside",
        increasing=dict(marker=dict(color="#1f77b4")),
        decreasing=dict(marker=dict(color="#d62728")),
        totals=dict(marker=dict(color="#7f7f7f")),
        connector=dict(line=dict(color="#bbbbbb"))))
    fig.update_layout(height=430, yaxis_title="Units per day", showlegend=False,
                      margin=dict(l=10, r=10, t=20, b=10))
    show_chart(fig)
    if row["pred_raw"] < 0:
        st.caption("The raw model output was below zero, so the forecast is shown as 0.")

    st.subheader("In plain English")
    name = prods.set_index("stock_code").loc[code, "description"]
    st.write(f"The model forecasts **{row['pred_point']:.0f} units** of *{name}* for "
             f"**{tdate.strftime('%A %d %B %Y')}**. A typical product-day sells about "
             f"{row['base_value']:.0f} units, so the drivers below move the forecast "
             f"{'up' if row['pred_raw'] > row['base_value'] else 'down'} by "
             f"{abs(row['pred_raw'] - row['base_value']):.0f} units in total.")
    for lab, g in items:
        verb = "raises" if g["effect"] > 0 else "lowers"
        val = f" ({g['value']})" if g["value"] else ""
        st.write(f"- **{lab}**{val} {verb} the forecast by {abs(g['effect']):.1f} units.")
    st.write(f"- All remaining features together contribute {other:+.1f} units.")
    st.caption("Day-of-week and month effects refer to the forecast date. "
               "'Product identity' means this product sells more or less than the "
               "average product, regardless of recent trends.")

    st.divider()
    st.subheader(f"What drives {h}-day forecasts overall")
    imp = query("SELECT feature, mean_abs_shap FROM feature_importance "
                "WHERE horizon = ? ORDER BY mean_abs_shap DESC LIMIT 12", (h,))
    cyc = ("dow_sin", "dow_cos", "month_sin", "month_cos")
    imp["name"] = [feat_label(f) + (" (cyclic encoding)" if f in cyc else "")
                   for f in imp["feature"]]
    imp = imp.iloc[::-1]
    fig2 = go.Figure(go.Bar(x=imp["mean_abs_shap"], y=imp["name"], orientation="h",
                            marker_color="#1f77b4"))
    fig2.update_layout(height=420, xaxis_title="Average effect on forecast (units)",
                       margin=dict(l=10, r=10, t=10, b=10))
    show_chart(fig2)

# ====================================================================
# Page 4: Reorder
# ====================================================================
def read_fresh(sql, params=()):
    """Uncached read, used for the reorder log so new rows appear at once."""
    con = sqlite3.connect(DB)
    try:
        return pd.read_sql_query(sql, con, params=params)
    finally:
        con.close()


def pick_horizon(lead_days):
    return 1 if lead_days <= 3 else (7 if lead_days <= 14 else 28)


def page_reorder():
    st.title("Reorder suggestion")
    st.caption("Turns the forecast into an order recommendation. "
               "Each saved suggestion is stored in the database log.")

    prods = query("SELECT stock_code, description FROM products ORDER BY description")
    label = dict(zip(prods["stock_code"],
                     prods["description"] + " (" + prods["stock_code"] + ")"))

    c1, c2 = st.columns([3, 2])
    code = c1.selectbox("Product", prods["stock_code"], format_func=lambda c: label[c],
                        key="ro_code")
    service = c2.radio("Service level",
                       ["Standard (forecast only)", "High (p90 safety stock)"],
                       key="ro_service")
    c3, c4, c5 = st.columns(3)
    on_hand = c3.number_input("Stock on hand (units)", min_value=0, value=100,
                              step=10, key="ro_stock")
    lead = c4.number_input("Supplier lead time (days)", min_value=1, max_value=60,
                           value=7, step=1, key="ro_lead")
    cover = c5.number_input("Extra days of stock to order", min_value=0, max_value=60,
                            value=7, step=1, key="ro_cover")

    h = pick_horizon(int(lead))
    fc = query("SELECT origin_date, target_date, pred_point, p90 FROM forecasts "
               "WHERE stock_code = ? AND horizon = ? ORDER BY origin_date DESC LIMIT 1",
               (code, h))
    if fc.empty:
        st.warning("No forecast available for this product.")
        return
    f = fc.iloc[0]
    daily, p90 = float(f["pred_point"]), float(f["p90"])
    high = service.startswith("High")

    expected = daily * lead
    safety = max(p90 - daily, 0.0) * (lead ** 0.5) if high else 0.0
    rop = expected + safety
    order_up_to = rop + cover * daily
    need = on_hand <= rop
    order_qty = max(0.0, order_up_to - on_hand) if need else 0.0
    days_left = on_hand / daily if daily > 0.05 else float("inf")

    st.caption(f"Based on the {h}-day-ahead forecast made on {f['origin_date']} "
               f"(for {f['target_date']}): about {daily:.1f} units per day, "
               f"upper planning level (p90) {p90:.1f}.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Expected demand in lead time", f"{expected:.0f} units")
    m2.metric("Safety stock", f"{safety:.0f} units")
    m3.metric("Reorder point", f"{rop:.0f} units")
    m4.metric("Suggested order", f"{order_qty:.0f} units")

    if need:
        st.error(f"Order now: stock ({on_hand:.0f}) is at or below the reorder point "
                 f"({rop:.0f}). Order {order_qty:.0f} units.")
    else:
        extra = "" if days_left == float("inf") else f" Current stock lasts about {days_left:.0f} days."
        st.success(f"No order needed yet: stock ({on_hand:.0f}) is above the reorder "
                   f"point ({rop:.0f}).{extra}")

    fig = go.Figure(go.Bar(
        x=[on_hand, rop, order_up_to],
        y=["Stock on hand", "Reorder point", "Order-up-to level"],
        orientation="h", marker_color=["#7f7f7f", "#e67e22", "#1f77b4"],
        text=[f"{v:.0f}" for v in (on_hand, rop, order_up_to)], textposition="outside"))
    fig.update_layout(height=230, margin=dict(l=10, r=40, t=10, b=10),
                      xaxis_title="Units")
    show_chart(fig)

    cov = query("SELECT AVG(actual <= p90) * 100 AS c, COUNT(*) AS n FROM forecasts "
                "WHERE stock_code = ? AND horizon = ? AND actual > 0", (code, h))
    if cov["n"][0] > 0:
        st.caption(f"Reliability check: on days with sales, demand stayed below p90 on "
                   f"{cov['c'][0]:.0f}% of {int(cov['n'][0])} days for this product. "
                   f"Across all products this is about 85%, a little under the 90% "
                   f"p90 is meant to give.")

    with st.expander("How this is calculated"):
        st.markdown(
            "- **Forecast used:** the lead time picks the horizon (1-3 days: 1-day, "
            "4-14 days: 7-day, more: 28-day).\n"
            "- **Expected demand** = daily forecast × lead time.\n"
            "- **Safety stock** (high service only) = (p90 − forecast) × √lead time.\n"
            "- **Reorder point** = expected demand + safety stock.\n"
            "- **Order** when stock ≤ reorder point; order up to reorder point + "
            "extra days × daily forecast.\n\n"
            "This is a simplified rule that treats days as independent and ignores "
            "holding and ordering costs, the same level of simplification as the "
            "base paper's inventory simulation.")

    if st.button("Save suggestion to log"):
        con = sqlite3.connect(DB)
        con.execute("PRAGMA foreign_keys = ON")
        con.execute(
            "INSERT INTO reorder_log (stock_code, horizon, on_hand, lead_time_days, "
            "service_level, expected_demand, safety_stock, suggested_order) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (code, int(h), float(on_hand), int(lead), "High" if high else "Standard",
             float(expected), float(safety), float(order_qty)))
        con.commit()
        con.close()
        st.success("Saved to the reorder log.")

    st.subheader("Saved suggestions")
    log = read_fresh(
        "SELECT l.id, l.created_at, p.description AS product, l.horizon, l.on_hand, "
        "l.lead_time_days, l.service_level, ROUND(l.expected_demand, 1) AS expected_demand, "
        "ROUND(l.safety_stock, 1) AS safety_stock, ROUND(l.suggested_order, 0) AS suggested_order "
        "FROM reorder_log l JOIN products p ON p.stock_code = l.stock_code "
        "ORDER BY l.id DESC LIMIT 20")
    if log.empty:
        st.info("No suggestions saved yet.")
    else:
        st.dataframe(log, hide_index=True)
        st.download_button("Download log as CSV", log.to_csv(index=False),
                           file_name="reorder_log.csv", mime="text/csv")
# ====================================================================
# Page 5: Performance
# ====================================================================
def page_performance():
    st.title("Model performance")
    st.caption("All figures come from the test period (forecasts made from "
               "2011-07-19 to 2011-12-08), which the models never saw in training.")

    # ---------- 1. accuracy by horizon ----------
    st.subheader("1. Accuracy by horizon")
    m = query("SELECT * FROM model_metrics")
    names = {"baseline (paper)": "Paper baseline (1-day only)",
             "proposed": "Proposed model",
             "MovingAvg7": "7-day moving average"}
    order = {"Paper baseline (1-day only)": 0, "Proposed model": 1,
             "7-day moving average": 2}
    m["model"] = m["model"].map(names)
    m["o"] = m["model"].map(order)
    m = m.sort_values(["horizon", "o"]).drop(columns="o")
    m = m.rename(columns={"horizon": "Horizon (days)", "model": "Model",
                          "rmse": "RMSE", "mae": "MAE", "r2": "R²",
                          "wape": "WAPE %", "mase": "MASE"})
    st.dataframe(m.round(3), hide_index=True)
    st.caption("The proposed model matches the paper-style baseline at 1 day and "
               "beats the moving average by about 10% at every horizon. "
               "MASE below 1 means better than repeating yesterday's demand.")

    # ---------- 2. ablation ----------
    st.subheader("2. What each part of the model contributes (1-day ahead)")
    ab = query("SELECT * FROM ablation")
    ref = float(ab.loc[ab["config"].str.startswith("D PROPOSED"), "rmse"].iloc[0])
    ab["rmse_change"] = ab["rmse"] - ref
    show = ab[["config", "n_features", "rmse", "r2", "rmse_novdec", "rmse_change"]].copy()
    show.columns = ["Configuration", "Features", "RMSE", "R²",
                    "RMSE (Nov 15 - Dec 8)", "RMSE change vs proposed"]
    st.dataframe(show.round(3), hide_index=True)

    bars = ab[~ab["config"].str.startswith("D PROPOSED")].sort_values("rmse_change")
    fig = go.Figure(go.Bar(
        x=bars["rmse_change"], y=bars["config"], orientation="h",
        marker_color=["#d62728" if v > 0.1 else "#9AA0A6" for v in bars["rmse_change"]]))
    fig.update_layout(height=380, xaxis_title="RMSE change vs proposed model "
                      "(higher = worse)", margin=dict(l=10, r=10, t=10, b=10))
    show_chart(fig)
    st.markdown(
        "- **Removing the temporal (day-of-week) features hurts most**, followed by the "
        "rolling statistics. Day of week matters strongly because this retailer has "
        "almost no Saturday sales.\n"
        "- **Using past-only prices costs no accuracy**, so the pipeline is leak-free at "
        "no price.\n"
        "- **Holiday features changed accuracy by less than 0.1 RMSE.** With only one "
        "pre-Christmas season in the training data the model cannot learn a reliable "
        "seasonal pattern, so this is reported as a neutral result and a limitation.\n"
        "- Differences below about 0.1 RMSE are within noise, even when a significance "
        "test reports a tiny p-value on 21,000 rows.")

    # ---------- 3. range forecast reliability ----------
    st.subheader("3. How reliable is the upper planning level (p90)?")
    r = query(
        "SELECT horizon, AVG(actual = 0) * 100 AS zero_share, "
        "AVG(actual <= p90) * 100 AS cov_all, "
        "AVG(CASE WHEN actual > 0 THEN (actual <= p90) END) * 100 AS cov_sales, "
        "AVG(p90) AS mean_p90, AVG(actual) AS mean_actual "
        "FROM forecasts GROUP BY horizon ORDER BY horizon")
    r.columns = ["Horizon (days)", "Zero-demand days %", "Demand ≤ p90 (all days) %",
                 "Demand ≤ p90 (days with sales) %", "Average p90", "Average demand"]
    st.dataframe(r.round(1), hide_index=True)
    st.caption("p90 is meant to cover 90% of days. It does on all days, but on days "
               "with sales it covers about 85%, so safety stock built from it is "
               "slightly optimistic. The lower quantile (p10) is always 0 because "
               "about 39% of product-days have no sales, so no lower band is shown.")

    # ---------- 4. predictability by product ----------
    st.subheader("4. Which products are easiest and hardest to forecast? (1-day)")
    pr = query(
        "SELECT p.description AS product, AVG(f.actual) AS avg_demand, "
        "AVG(ABS(f.pred_point - f.actual)) AS mae, "
        "100.0 * SUM(ABS(f.pred_point - f.actual)) / SUM(f.actual) AS wape "
        "FROM forecasts f JOIN products p ON p.stock_code = f.stock_code "
        "WHERE f.horizon = 1 GROUP BY f.stock_code "
        "HAVING AVG(f.actual) >= 5 ORDER BY wape")
    pr.columns = ["Product", "Avg daily demand", "MAE (units)", "WAPE %"]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Most predictable**")
        st.dataframe(pr.head(10).round(1), hide_index=True)
    with c2:
        st.markdown("**Least predictable**")
        st.dataframe(pr.tail(10).iloc[::-1].round(1), hide_index=True)
    st.caption("WAPE = total absolute error divided by total demand. Lower is better. "
               "Only products averaging at least 5 units per day are listed.")

    # ---------- 5. feature importance ----------
    st.subheader("5. Top drivers by horizon (average effect on the forecast, units)")
    imp = query("SELECT horizon, feature, mean_abs_shap FROM feature_importance")
    cyc = ("dow_sin", "dow_cos", "month_sin", "month_cos")
    cols = {}
    for h in [1, 7, 28]:
        t = imp[imp["horizon"] == h].nlargest(8, "mean_abs_shap")
        cols[f"{h}-day"] = [
            f"{feat_label(f)}{' (cyclic)' if f in cyc else ''}  ({v:.1f})"
            for f, v in zip(t["feature"], t["mean_abs_shap"])]
    st.dataframe(pd.DataFrame(cols, index=range(1, 9)))
    st.caption("Product identity and Christmas proximity become more important as the "
               "horizon grows, while recent demand matters most for short horizons.")

    # ---------- 6. limitations ----------
    with st.expander("Limitations of this study"):
        st.markdown(
            "- **One dataset:** a single UK online wholesaler, two years of data, "
            "150 top products.\n"
            "- **One Christmas in training:** holiday effects cannot be learned reliably.\n"
            "- **Intermittent demand:** about 39% of product-days have zero sales, which "
            "caps R² around 0.3 and makes the lower quantile uninformative.\n"
            "- **p90 coverage on sales days is about 85%,** a little below the 90% target.\n"
            "- **Reorder rule is simplified:** it ignores holding and ordering costs and "
            "treats days as independent.\n"
            "- **Product selection:** top 150 by units sold, which differs from the "
            "base paper's selection, so absolute numbers are not directly comparable.")

# ====================================================================
# Navigation
# ====================================================================
st.sidebar.title("Sales Forecasting")
page = st.sidebar.radio("Page", ["Overview", "Forecast", "Explain", "Reorder",
                                 "Performance"])
st.sidebar.caption("Data: UCI Online Retail II, 150 products.\n\n"
                   "Model: LightGBM, 1/7/28-day horizons.")

if page == "Overview":
    page_overview()
elif page == "Forecast":
    page_forecast()
elif page == "Explain":
    page_explain()
elif page == "Reorder":
    page_reorder()
else:
    page_performance()