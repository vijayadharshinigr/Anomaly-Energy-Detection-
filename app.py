from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import ID_COL, clean_readings, forecast_next, make_features, possible_causes, reading_cols

BASE = Path(__file__).parent
st.set_page_config(page_title="Smart Electrical energy anomaly detection", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(BASE / "models" / "model.joblib")


@st.cache_data
def load_sample():
    return pd.read_csv(BASE / "data" / "sample_customers.csv")


if not (BASE / "models" / "model.joblib").exists():
    st.error("Model file not found. Run `python train_model.py` first.")
    st.stop()
bundle = load_bundle()

# ---------- Sidebar: data and settings ----------
st.sidebar.header("Data")
source = st.sidebar.radio("Meter readings", ["Sample customers", "Upload CSV"])
if source == "Upload CSV":
    up = st.sidebar.file_uploader("CSV with one row per customer", type="csv")
    if up is None:
        st.info("Upload a CSV with a CONS_NO column and one column per day of readings, or switch to the sample customers.")
        st.stop()
    raw = pd.read_csv(up)
else:
    raw = load_sample()

st.sidebar.header("Settings")
thr = st.sidebar.slider("Flag customers with risk score above", 0.05, 0.95, float(bundle["threshold"]), 0.01)
tariff = st.sidebar.number_input("Assumed tariff (₹ per unit)", min_value=0.0, value=6.0, step=0.5)

cols = reading_cols(raw)
n = bundle["n_days"]
if len(cols) != n:
    st.error(f"The model needs {n} daily reading columns, but this file has {len(cols)}.")
    st.stop()

clean = clean_readings(raw, cols, bundle["cap"]).reset_index(drop=True)
feats = make_features(clean)
risk = bundle["clf"].predict_proba(feats[bundle["features"]])[:, 1]
ids = raw[ID_COL].astype(str).to_numpy() if ID_COL in raw else raw.index.astype(str).to_numpy()

res = pd.DataFrame({
    "Customer": ids,
    "Risk score": risk,
    "Average daily units": feats["mean"].round(2).to_numpy(),
    "Zero-usage days": (feats["zero_frac"] * n).round().astype(int).to_numpy(),
})
res["Flagged"] = res["Risk score"] >= thr

order = np.argsort(-risk).tolist()
pick = st.sidebar.selectbox("Customer to inspect", order, format_func=lambda i: f"{ids[i]}  (risk {risk[i]:.2f})")

st.title("Smart Electrical energy anomaly detection")
st.caption("Finds customers whose electricity use looks unusual, forecasts their next 7 days, and suggests possible causes.")

tab1, tab2, tab3 = st.tabs(["Anomaly detection", "Spend forecast", "Possible causes"])

# ---------- Tab 1 ----------
with tab1:
    flagged = res[res["Flagged"]].sort_values("Risk score", ascending=False)
    a, b, c = st.columns(3)
    a.metric("Customers checked", f"{len(res):,}")
    b.metric("Flagged as unusual", f"{len(flagged):,}")
    c.metric("Share flagged", f"{len(flagged) / len(res):.1%}")

    st.subheader("Most unusual customers")
    st.dataframe(
        flagged.drop(columns="Flagged").head(50),
        hide_index=True,
        column_config={"Risk score": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f")},
    )
    st.download_button("Download flagged customers (CSV)", flagged.to_csv(index=False), "flagged_customers.csv")
    st.plotly_chart(px.histogram(res, x="Risk score", nbins=40, title="Distribution of risk scores"))

# ---------- Tab 2 ----------
with tab2:
    series = clean.iloc[pick].to_numpy(float)
    fc = forecast_next(bundle["reg"], series, 7)
    days = list(range(1, n + 1))
    fdays = list(range(n + 1, n + 8))
    a, b, c = st.columns(3)
    a.metric("Units used, last 7 days", f"{series[-7:].sum():.1f}")
    b.metric("Forecast units, next 7 days", f"{sum(fc):.1f}")
    c.metric("Estimated cost, next 7 days", f"₹{sum(fc) * tariff:,.0f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=days, y=series, name="Actual (cleaned)", mode="lines"))
    fig.add_trace(go.Scatter(x=[n] + fdays, y=[series[-1]] + fc, name="Forecast", mode="lines", line=dict(dash="dash")))
    fig.update_layout(title=f"Customer {ids[pick]}: daily units", xaxis_title="Day", yaxis_title="Units")
    st.plotly_chart(fig)
    st.caption(f"If usage stays like the forecast, a 30-day bill would be about ₹{np.mean(fc) * 30 * tariff:,.0f}. "
               "Cost uses the tariff set in the sidebar, and readings are assumed to be in kWh.")

# ---------- Tab 3 ----------
with tab3:
    a, b = st.columns(2)
    a.metric("Risk score", f"{risk[pick]:.2f}")
    b.metric("Status", "Flagged as unusual" if risk[pick] >= thr else "Looks normal")

    st.subheader("Possible causes")
    for line in possible_causes(feats.iloc[pick]):
        st.markdown(f"- {line}")
    st.caption("These reasons come from simple rules on the usage pattern. They are indicative only and do not confirm theft.")

    imp = pd.Series(bundle["importances"]).sort_values()
    st.plotly_chart(px.bar(imp, orientation="h", title="What the model looks at most",
                           labels={"value": "Importance", "index": "Feature"}))

with st.expander("About the data and limits"):
    st.markdown(
        "- The data covers only 26 days per customer, so forecasts look 7 days ahead, not a full month.\n"
        "- The training labels come from a theft-labelled dataset, but this app flags unusual usage and "
        "suggests possible causes. It does not confirm theft.\n"
        "- Extreme readings are capped at the 99.9th percentile and gaps are filled before scoring.\n"
        "- Only about 8% of customers are flagged in the training data, so precision and recall matter more than accuracy."
    )