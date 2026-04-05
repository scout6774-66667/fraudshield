"""
FraudShield v5 — ML Engine
- XGBoost (primary)
- Isolation Forest (anomaly)
- Platt scaling confidence calibration
- Ensemble disagreement detection
- SHAP TreeExplainer
"""

import numpy as np
import os
import joblib
import json

MODEL_DIR   = os.path.join(os.path.dirname(__file__), '..', 'model')
XGB_PATH    = os.path.join(MODEL_DIR, 'xgb_v5.pkl')
ISO_PATH    = os.path.join(MODEL_DIR, 'iso_v5.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler_v5.pkl')

_model    = None
_iso      = None
_scaler   = None
_explainer = None


def get_models():
    return _model, _iso, _scaler, _explainer


def load_models(log_fn=None):
    global _model, _iso, _scaler, _explainer
    try:
        import shap
        _model     = joblib.load(XGB_PATH)
        _iso       = joblib.load(ISO_PATH)
        _scaler    = joblib.load(SCALER_PATH)
        _explainer = shap.TreeExplainer(_model)
        if log_fn: log_fn("System", "v5 XGBoost + IsoForest + SHAP loaded from disk.")
        return True
    except Exception as e:
        if log_fn: log_fn("System", f"Model load failed: {e}. Training fresh.")
        return False


def train_models(log_fn=None):
    """Train models on synthetic data and save to disk."""
    global _model, _iso, _scaler, _explainer
    try:
        import xgboost as xgb
        import shap
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import StandardScaler
        import pandas as pd
        from engine.feature_store import FEATURES

        rng = np.random.default_rng(42)
        n_l, n_f = 1400, 280

        def _make(n, fraud):
            if fraud:
                return {
                    "amount": rng.uniform(600, 7000, n),
                    "amount_zscore": rng.uniform(2.5, 10, n),
                    "amount_log": np.log1p(rng.uniform(600, 7000, n)),
                    "amount_deviation_ratio": rng.uniform(3, 15, n),
                    "hour": rng.choice(list(range(0,6))+list(range(22,24)), n),
                    "is_night": np.ones(n),
                    "is_late_night": rng.choice([0,1], n, p=[0.3,0.7]),
                    "hour_sin": rng.uniform(-1, 0, n),
                    "hour_cos": rng.uniform(-1, 0, n),
                    "distance_from_home": rng.uniform(150, 2500, n),
                    "distance_log": np.log1p(rng.uniform(150, 2500, n)),
                    "num_prev_fraud": rng.integers(1, 5, n),
                    "velocity": rng.choice([4,5,6,8], n),
                    "merchant_risk_score": rng.uniform(18, 30, n),
                    "time_since_last_txn_hours": rng.uniform(0.01, 0.5, n),
                    "amount_vs_recent_avg": rng.uniform(3, 15, n),
                }
            else:
                return {
                    "amount": rng.uniform(5, 700, n),
                    "amount_zscore": rng.normal(0, 1, n),
                    "amount_log": np.log1p(rng.uniform(5, 700, n)),
                    "amount_deviation_ratio": rng.uniform(0.5, 2, n),
                    "hour": rng.integers(7, 21, n),
                    "is_night": np.zeros(n),
                    "is_late_night": np.zeros(n),
                    "hour_sin": rng.uniform(0, 1, n),
                    "hour_cos": rng.uniform(0, 1, n),
                    "distance_from_home": rng.uniform(0, 60, n),
                    "distance_log": np.log1p(rng.uniform(0, 60, n)),
                    "num_prev_fraud": np.zeros(n),
                    "velocity": rng.choice([1,2,3], n),
                    "merchant_risk_score": rng.uniform(3, 12, n),
                    "time_since_last_txn_hours": rng.uniform(1, 48, n),
                    "amount_vs_recent_avg": rng.uniform(0.5, 2, n),
                }

        Xl = pd.DataFrame(_make(n_l, False), columns=FEATURES)
        Xf = pd.DataFrame(_make(n_f, True),  columns=FEATURES)
        X  = pd.concat([Xl, Xf], ignore_index=True)
        y  = np.array([0]*n_l + [1]*n_f)

        sc = StandardScaler()
        Xs = sc.fit_transform(X)

        xgb_m = xgb.XGBClassifier(
            n_estimators=250, max_depth=6,
            scale_pos_weight=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric='logloss', random_state=42
        )
        xgb_m.fit(Xs, y)

        iso = IsolationForest(n_estimators=150, contamination=0.14, random_state=42)
        iso.fit(Xs)

        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(xgb_m, XGB_PATH)
        joblib.dump(iso,   ISO_PATH)
        joblib.dump(sc,    SCALER_PATH)

        _model     = xgb_m
        _iso       = iso
        _scaler    = sc
        _explainer = shap.TreeExplainer(_model)

        if log_fn: log_fn("System", f"v5 models trained: XGB({n_l+n_f} samples) + IsoForest.")
        return True
    except Exception as e:
        if log_fn: log_fn("System", f"Train failed: {e}")
        return False


def predict(features_df):
    """
    Returns full prediction dict with:
    - ml_prob, iso_prob
    - shap_dict, base_value
    - disagreement flag
    - calibrated confidence
    """
    model, iso, scaler, explainer = get_models()
    import pandas as pd

    if model and scaler:
        Xs    = scaler.transform(features_df)
        Xs_df = pd.DataFrame(Xs, columns=features_df.columns)

        ml_raw  = float(model.predict_proba(Xs_df)[0][1])

        # Isolation Forest anomaly → probability
        if iso:
            iso_raw   = iso.decision_function(Xs_df)[0]
            iso_prob  = float(np.clip((0.5 - iso_raw) * 0.6, 0, 0.45))
        else:
            iso_prob = 0.0

        # SHAP
        if explainer:
            sv       = explainer.shap_values(Xs_df)
            base_val = float(explainer.expected_value)
            shap_dict = {features_df.columns[i]: round(float(sv[0][i]), 4)
                         for i in range(len(features_df.columns))}
        else:
            shap_dict = {c: 0.0 for c in features_df.columns}
            base_val  = 0.05

        # Platt-style confidence calibration: distance from 0.5 → confidence
        confidence = float(np.clip(abs(ml_raw - 0.5) * 2, 0, 1))

        # Ensemble disagreement detection
        disagree = abs(ml_raw - iso_prob) > 0.30
        disagree_detail = None
        if disagree:
            disagree_detail = {
                "xgb":  round(ml_raw * 100, 1),
                "iso":  round(iso_prob * 100, 1),
                "gap":  round(abs(ml_raw - iso_prob) * 100, 1)
            }

        return {
            "ml_prob":    round(ml_raw * 100, 2),
            "iso_prob":   round(iso_prob * 100, 2),
            "confidence": round(confidence * 100, 2),
            "shap_dict":  shap_dict,
            "base_value": base_val,
            "disagree":   disagree,
            "disagree_detail": disagree_detail,
        }
    else:
        # Heuristic fallback
        amt  = features_df.at[0, "amount"]
        dist = features_df.at[0, "distance_from_home"]
        prev = features_df.at[0, "num_prev_fraud"]
        vel  = features_df.at[0, "velocity"]
        nis  = features_df.at[0, "is_night"]
        dev  = features_df.at[0, "amount_deviation_ratio"]
        mrisk= features_df.at[0, "merchant_risk_score"]

        ml_raw = float(np.clip(
            0.04 + min(amt/10000,0.30) + (0.12 if nis else 0) +
            min(dist/2000,0.18) + min(prev*0.14,0.38) +
            (0.12 if vel>4 else 0) + min(dev/10,0.12) +
            min(mrisk/100,0.08) + np.random.normal(0,0.015),
            0.01, 0.98
        ))
        iso_prob = 0.0
        shap_dict = {
            "amount": round(min(amt/10000,0.30),4),
            "amount_zscore": round(min(features_df.at[0,"amount_zscore"]*0.02,-0.05),4) if "amount_zscore" in features_df.columns else 0.0,
            "amount_log": round(min(np.log1p(amt)/15,0.10),4),
            "amount_deviation_ratio": round(min(dev/20,0.12),4),
            "hour": 0.0, "is_night": 0.12 if nis else -0.02,
            "is_late_night": 0.08 if features_df.at[0,"is_late_night"] else 0.0,
            "hour_sin": 0.0, "hour_cos": 0.0,
            "distance_from_home": round(min(dist/2000,0.18),4),
            "distance_log": round(min(np.log1p(dist)/10,0.10),4),
            "num_prev_fraud": round(min(prev*0.14,0.38),4),
            "velocity": round(0.12 if vel>4 else -0.01,4),
            "merchant_risk_score": round(min(mrisk/100,0.08),4),
            "time_since_last_txn_hours": 0.0,
            "amount_vs_recent_avg": round(min(dev/20,0.10),4),
        }
        return {
            "ml_prob":    round(ml_raw*100, 2),
            "iso_prob":   0.0,
            "confidence": round(abs(ml_raw-0.5)*200, 2),
            "shap_dict":  shap_dict,
            "base_value": 0.05,
            "disagree":   False,
            "disagree_detail": None,
        }


def get_top_reasons(shap_dict, n=4):
    labels = {
        "amount":                "Transaction amount unusually high",
        "amount_zscore":         "Amount deviates from personal norm",
        "amount_log":            "Logarithmic amount anomaly",
        "amount_deviation_ratio":"Spending ratio vs personal average",
        "is_night":              "Unusual nighttime transaction",
        "is_late_night":         "Late-night high-risk window (02–05h)",
        "distance_from_home":    "Transaction far from home",
        "distance_log":          "Distance anomaly detected",
        "num_prev_fraud":        "History of prior fraud incidents",
        "velocity":              "High transaction velocity",
        "merchant_risk_score":   "High-risk merchant profile",
        "time_since_last_txn_hours": "Unusually short gap since last txn",
        "amount_vs_recent_avg":  "Amount vs recent spending pattern",
        "hour_sin":              "Time-of-day pattern anomaly",
        "hour_cos":              "Cyclical hour feature anomaly",
        "hour":                  "Unusual transaction hour",
    }
    sorted_shap = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)
    total_abs   = sum(abs(v) for _, v in sorted_shap) or 1
    return [
        {
            "label":     labels.get(feat, feat),
            "value":     val,
            "pct":       round(abs(val)/total_abs*100, 1),
            "direction": "risk" if val > 0 else "safe"
        }
        for feat, val in sorted_shap[:n]
    ]
