"""Run once from the project folder:  python train_model.py"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest, RandomForestClassifier
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_predict, train_test_split

from core import LABEL_COL, LAGS, clean_readings, make_features, reading_cols

BASE = Path(__file__).parent
DATA = BASE / "data" / "datasetsmall.csv"
(BASE / "models").mkdir(exist_ok=True)

df = pd.read_csv(DATA)
cols = reading_cols(df)
cap = df[cols].apply(pd.to_numeric, errors="coerce").stack().quantile(0.999)
clean = clean_readings(df, cols, cap)
X, y = make_features(clean), df[LABEL_COL]
print(f"{len(df)} customers, {len(cols)} days, cap = {cap:.2f}")

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 1) Supervised anomaly model (uses the FLAG label)
rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced_subsample",
                            n_jobs=-1, random_state=42)
oof = cross_val_predict(rf, Xtr, ytr, cv=3, method="predict_proba")[:, 1]
p, r, t = precision_recall_curve(ytr, oof)
thr = float(t[np.argmax((2 * p * r / (p + r + 1e-9))[:-1])])  # threshold with best F1 on training folds
rf.fit(Xtr, ytr)
prob = rf.predict_proba(Xte)[:, 1]
pred = (prob >= thr).astype(int)

# 2) Unsupervised comparison (ignores the label while training)
iso = IsolationForest(n_estimators=200, contamination=float(ytr.mean()), random_state=42).fit(Xtr)
iso_score = -iso.score_samples(Xte)
iso_pred = (iso.predict(Xte) == -1).astype(int)


def row(name, y_true, y_pred, score):
    return {"model": name,
            "precision": round(precision_score(y_true, y_pred, zero_division=0), 3),
            "recall": round(recall_score(y_true, y_pred), 3),
            "f1": round(f1_score(y_true, y_pred), 3),
            "roc_auc": round(roc_auc_score(y_true, score), 3),
            "pr_auc": round(average_precision_score(y_true, score), 3)}


results = pd.DataFrame([row("Random Forest (supervised)", yte, pred, prob),
                        row("Isolation Forest (unsupervised)", yte, iso_pred, iso_score)])
results.loc[len(results)] = {"model": "Baseline: random guess (PR-AUC = flagged share)", "precision": None,
                             "recall": None, "f1": None, "roc_auc": 0.5, "pr_auc": round(float(yte.mean()), 3)}
print(results.to_string(index=False))

# 3) Forecaster: predict tomorrow from the previous 7 days, shared across customers
def windows(arr):
    xs = [arr[:, t - LAGS:t] for t in range(LAGS, arr.shape[1])]
    ys = [arr[:, t] for t in range(LAGS, arr.shape[1])]
    return np.vstack(xs), np.concatenate(ys)


tr_ids = Xtr.sample(min(6000, len(Xtr)), random_state=42).index
Xw, yw = windows(clean.loc[tr_ids].to_numpy(float))
reg = HistGradientBoostingRegressor(max_iter=200, random_state=42).fit(Xw, yw)
Xv, yv = windows(clean.loc[Xte.index].to_numpy(float))
mae_model = mean_absolute_error(yv, reg.predict(Xv))
mae_naive = mean_absolute_error(yv, Xv.mean(axis=1))
forecast = {"mae_model": round(float(mae_model), 3), "mae_naive_7day_average": round(float(mae_naive), 3)}
print("Forecast MAE:", forecast)

joblib.dump({"clf": rf, "reg": reg, "threshold": thr, "cap": float(cap), "n_days": len(cols),
             "features": list(X.columns), "importances": dict(zip(X.columns, rf.feature_importances_))},
            BASE / "models" / "model.joblib")
results.to_csv(BASE / "models" / "results.csv", index=False)
(BASE / "models" / "forecast_results.json").write_text(json.dumps(forecast, indent=2))
df.sample(1000, random_state=42).to_csv(BASE / "data" / "sample_customers.csv", index=False)
print("Saved models/model.joblib, models/results.csv, data/sample_customers.csv")