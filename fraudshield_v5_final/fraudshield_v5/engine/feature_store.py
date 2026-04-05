"""
FraudShield v5 — Advanced Feature Engineering
- Context-aware features
- Sequence/time-based features
- Behavioral deviation features
- Cyclical time encoding
"""

import numpy as np
import pandas as pd
from datetime import datetime


FEATURES = [
    'amount', 'amount_zscore', 'amount_log', 'amount_deviation_ratio',
    'hour', 'is_night', 'is_late_night', 'hour_sin', 'hour_cos',
    'distance_from_home', 'distance_log',
    'num_prev_fraud', 'velocity',
    'merchant_risk_score',
    'time_since_last_txn_hours',
    'amount_vs_recent_avg',
]


def engineer_features(raw_data, behavior=None, merchant_risk_map=None):
    """
    Builds 16-feature vector from raw inputs + customer context.
    Returns pd.DataFrame with one row.
    """
    if merchant_risk_map is None:
        merchant_risk_map = {}

    amt   = float(raw_data.get("amount", 0))
    hr    = int(raw_data.get("hour", datetime.now().hour))
    dist  = float(raw_data.get("distance", 0))
    prev  = int(raw_data.get("num_prev_fraud", 0))
    vel   = int(raw_data.get("velocity", 1))
    merch = raw_data.get("merchant", "Unknown")

    # Behavior-aware stats
    avg_sp = float((behavior or {}).get("avg_spending", 250) or 250)
    recent_avg = float((behavior or {}).get("recent_avg", 250) or 250)
    last_ts = (behavior or {}).get("last_timestamp", None)

    # Time since last transaction
    if last_ts:
        try:
            last_dt = datetime.strptime(last_ts, "%Y-%m-%d %H:%M:%S")
            time_since = max((datetime.now() - last_dt).total_seconds() / 3600, 0.01)
        except:
            time_since = 1.0
    else:
        time_since = 24.0  # First transaction

    # Engineered features
    amt_z   = (amt - 250.0) / max(avg_sp * 0.5, 50)
    amt_log = float(np.log1p(amt))
    amt_dev = amt / recent_avg if recent_avg > 0 else 1.0
    is_night      = 1 if (hr < 6 or hr > 22) else 0
    is_late_night = 1 if (2 <= hr <= 5) else 0
    hour_sin = float(np.sin(2 * np.pi * hr / 24))
    hour_cos = float(np.cos(2 * np.pi * hr / 24))
    dist_log = float(np.log1p(dist))
    merch_risk = float(merchant_risk_map.get(merch, 10))
    amt_vs_recent = amt / recent_avg if recent_avg > 0 else 1.0

    features = {
        "amount":                  round(amt, 4),
        "amount_zscore":           round(amt_z, 4),
        "amount_log":              round(amt_log, 4),
        "amount_deviation_ratio":  round(min(amt_dev, 20.0), 4),
        "hour":                    hr,
        "is_night":                is_night,
        "is_late_night":           is_late_night,
        "hour_sin":                round(hour_sin, 4),
        "hour_cos":                round(hour_cos, 4),
        "distance_from_home":      round(dist, 4),
        "distance_log":            round(dist_log, 4),
        "num_prev_fraud":          prev,
        "velocity":                vel,
        "merchant_risk_score":     round(merch_risk, 4),
        "time_since_last_txn_hours": round(min(time_since, 48.0), 4),
        "amount_vs_recent_avg":    round(min(amt_vs_recent, 20.0), 4),
    }

    return pd.DataFrame([features], columns=FEATURES)
