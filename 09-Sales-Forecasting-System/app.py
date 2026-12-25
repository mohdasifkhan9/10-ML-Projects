"""Streamlit web application for Sales Forecasting System."""

import json
import pandas as pd
import streamlit as st

import config
from predict import generate_future_forecast, load_artifacts

st.set_page_config(page_title="Sales Forecasting System", page_icon="📈", layout="wide")
st.title("📈 Sales Forecasting System")
st.markdown("Forecast daily store sales using **Holt-Winters Exponential Smoothing** and **Random Forest (Lag Features)**.")

if not config.ARTIFACT_PATH.exists():
    st.error("Forecaster artifacts not found. Run `python train.py` or `python train.py --demo` first.")
    st.stop()

artifacts = load_artifacts()
daily = artifacts["daily_history"]

if config.METRICS_PATH.exists():
    with open(config.METRICS_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("dataset_source") == "demonstration_sample":
        st.warning("Currently using the small **demonstration sample sales dataset** (`sample_store_sales.csv`).")
else:
    meta = None

tab_fc, tab_hist, tab_eval = st.tabs(["Future Forecast", "Historical Sales Analysis", "Forecast Evaluation"])

with tab_fc:
    days = st.slider("Forecast Horizon (Days Ahead)", min_value=7, max_value=60, value=14)
    fc_df = generate_future_forecast(days=days)

    chart_hist = daily.tail(45).set_index("date")[["sales"]].rename(columns={"sales": "Historical Sales"})
    chart_fc = fc_df.set_index("date")[["forecast_holtwinters", "forecast_rf", "forecast_ensemble"]].rename(
        columns={
            "forecast_holtwinters": "Holt-Winters",
            "forecast_rf": "Random Forest",
            "forecast_ensemble": "Ensemble Average",
        }
    )
    combined = pd.concat([chart_hist, chart_fc], axis=0)
    st.line_chart(combined)
    st.dataframe(fc_df, use_container_width=True)
    st.download_button(
        "Download Forecast CSV",
        data=fc_df.to_csv(index=False).encode("utf-8"),
        file_name="sales_forecast.csv",
        mime="text/csv",
    )

with tab_hist:
    st.subheader("Historical Daily Sales")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Days", len(daily))
    c2.metric("Average Daily Sales", f"{daily['sales'].mean():,.2f}")
    c3.metric("Max Daily Sales", f"{daily['sales'].max():,.2f}")
    st.line_chart(daily.set_index("date")["sales"])

with tab_eval:
    if meta:
        rows = [{"Model": v["label"], **v["metrics"]} for v in meta["models"].values()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        plot_path = config.PLOTS_DIR / "forecast_vs_actual.png"
        if plot_path.exists():
            st.image(str(plot_path), caption="Hold-Out Horizon: Forecast vs Actuals")
