"""Shared helpers used by train_model.py and app.py."""
import numpy as np
import pandas as pd

ID_COL, LABEL_COL = "CONS_NO", "FLAG"
LAGS = 7


def reading_cols(df):
    """Every column except the customer id and the label is a daily reading."""
    return [c for c in df.columns if c not in (ID_COL, LABEL_COL)]


def clean_readings(df, cols, cap):
    """Fill gaps along each customer's row, then cap extreme outliers."""
    r = df[cols].apply(pd.to_numeric, errors="coerce")
    r = r.interpolate(axis=1, limit_direction="both").fillna(0)
    return r.clip(lower=0, upper=cap)


def make_features(r):
    """Turn each customer's daily readings into a few behaviour features."""
    a = r.to_numpy(float)
    n, eps = a.shape[1], 1e-6
    mean, std = a.mean(1), a.std(1)
    days = np.arange(n)
    slope = ((days - days.mean()) * (a - mean[:, None])).sum(1) / ((days - days.mean()) ** 2).sum()
    last = a[:, -LAGS:].mean(1)
    before = a[:, :-LAGS].mean(1)
    drop = (a[:, :-1] - a[:, 1:]).max(1)
    f = pd.DataFrame({
        "mean": mean,
        "std": std,
        "median": np.median(a, 1),
        "max": a.max(1),
        "zero_frac": (a == 0).mean(1),
        "cv": (std / (mean + eps)).clip(0, 10),
        "peak_ratio": (a.max(1) / (mean + eps)).clip(0, 30),
        "slope_rel": (slope / (mean + eps)).clip(-1, 1),
        "last7_ratio": (last / (before + eps)).clip(0, 10),
        "max_day_drop_rel": (drop / (mean + eps)).clip(-30, 30),
    }, index=r.index)
    return f


def forecast_next(reg, series, days=7):
    """Recursive forecast: predict one day, add it to the history, repeat."""
    hist = [float(x) for x in series[-LAGS:]]
    out = []
    for _ in range(days):
        p = max(float(reg.predict([hist[-LAGS:]])[0]), 0.0)
        out.append(p)
        hist.append(p)
    return out


def possible_causes(f):
    """Rule-based, indicative reasons for a flagged customer (f = one row of features)."""
    if f["mean"] == 0:
        return ["All readings are zero for the whole period. Possible causes: meter inactive or "
                "disconnected, premises vacant, or the meter is bypassed."]
    out = []
    if f["zero_frac"] >= 0.3:
        out.append(f"{f['zero_frac']:.0%} of days show zero usage. Possible causes: frequent power "
                   "cuts, meter fault, or an intermittent bypass.")
    if f["last7_ratio"] < 0.5:
        out.append(f"Usage in the last 7 days is {1 - f['last7_ratio']:.0%} lower than earlier. "
                   "Possible causes: meter tampering, bypass, or reduced occupancy.")
    if f["last7_ratio"] > 2:
        out.append(f"Usage in the last 7 days is {f['last7_ratio']:.1f}x higher than earlier. "
                   "Possible causes: new heavy appliance, added occupants, or a meter reading error.")
    if f["peak_ratio"] > 5:
        out.append(f"The highest day is {f['peak_ratio']:.1f}x the average. Possible causes: a one-off "
                   "load, a meter reading error, or unrecorded usage on other days.")
    if f["cv"] > 1.5:
        out.append("Daily usage is very irregular compared with its average. Possible cause: "
                   "irregular occupancy or unstable metering.")
    if not out:
        out.append("No single rule stands out. Any flag comes from the overall usage pattern "
                   "compared with other customers.")
    return out