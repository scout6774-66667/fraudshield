"""
FraudShield v5 — Modular Dynamic Rule Engine
- Config-driven rule loading
- Per-user dynamic thresholds
- Velocity burst detection
- Geo-spatial impossible travel
- Merchant risk profiling
- Confidence-weighted scoring
"""

import json
import math
import os
from datetime import datetime, timedelta
from collections import defaultdict


# ── Load config ──────────────────────────────────────────────────────────────
CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', 'config', 'rules.json')

def _load_config():
    try:
        with open(CONFIG_PATH) as f:
            return json.load(f)
    except Exception:
        return {"rules": [], "merchant_risk_profiles": {}, "thresholds": {}}

CFG = _load_config()
RULE_MAP          = {r["id"]: r for r in CFG.get("rules", [])}
MERCHANT_RISK     = CFG.get("merchant_risk_profiles", {})
THRESHOLDS        = CFG.get("thresholds", {})

# ── Severity → base multiplier ────────────────────────────────────────────────
SEVERITY_MULT = {"critical": 1.0, "high": 0.75, "medium": 0.50, "low": 0.25}

# ── In-memory velocity / geo store (per customer) ────────────────────────────
# In production this would be Redis
_velocity_store  = defaultdict(list)   # {cust_id: [{"ts": datetime, "amount": float, "dist": float}]}
_location_store  = defaultdict(list)   # {cust_id: [{"ts": datetime, "dist": float}]}


def record_transaction_for_velocity(cust_id, ts, amount, distance, location_key=None):
    """Call BEFORE evaluating rules so velocity window is populated."""
    now = ts if isinstance(ts, datetime) else datetime.now()
    _velocity_store[cust_id].append({"ts": now, "amount": amount, "dist": distance})
    _location_store[cust_id].append({"ts": now, "dist": distance, "loc": location_key})
    # Prune to last 2 hours to keep memory clean
    cutoff = now - timedelta(hours=2)
    _velocity_store[cust_id]  = [e for e in _velocity_store[cust_id]  if e["ts"] > cutoff]
    _location_store[cust_id]  = [e for e in _location_store[cust_id]  if e["ts"] > cutoff]


def _velocity_in_window(cust_id, minutes=10):
    """Count transactions in last N minutes."""
    if not _velocity_store[cust_id]:
        return 0
    cutoff = datetime.now() - timedelta(minutes=minutes)
    return sum(1 for e in _velocity_store[cust_id] if e["ts"] > cutoff)


def _distinct_locations_in_window(cust_id, minutes=60):
    """Count distinct distance bands in last N minutes."""
    if not _location_store[cust_id]:
        return 1
    cutoff = datetime.now() - timedelta(minutes=minutes)
    recent = [e for e in _location_store[cust_id] if e["ts"] > cutoff]
    # Bucket distances into 50km zones
    zones = set(int(e["dist"] // 50) for e in recent)
    return len(zones)


def _geo_travel_speed(cust_id, current_dist_km):
    """Estimate travel speed from last transaction."""
    entries = _velocity_store[cust_id]
    if len(entries) < 2:
        return 0.0
    prev = entries[-2]
    now  = entries[-1]
    delta_t_hours = max((now["ts"] - prev["ts"]).total_seconds() / 3600, 1/60)
    delta_d_km    = abs(current_dist_km - prev.get("dist", 0))
    return delta_d_km / delta_t_hours  # km/h


# ── Core rule evaluation ──────────────────────────────────────────────────────
def evaluate_rules(raw_data, behavior, customer_id=None):
    """
    Returns:
        triggered  : list of rule result dicts
        safe       : list of safe-signal rule dicts
        rule_score : 0–100 additive score
        rule_boost : 0.0–1.0 for hybrid blending
    """
    cid     = customer_id or raw_data.get("customer_id", "ANON")
    amount  = float(raw_data.get("amount", 0))
    hour    = int(raw_data.get("hour", datetime.now().hour))
    dist    = float(raw_data.get("distance", 0))
    prev    = int(raw_data.get("num_prev_fraud", 0))
    vel     = int(raw_data.get("velocity", 1))
    merch   = raw_data.get("merchant", "Unknown")
    cat     = raw_data.get("category", "Online")
    dev     = behavior.get("deviation", 1.0)
    avg_sp  = behavior.get("avg_spending", 250.0) or 250.0

    window_vel = _velocity_in_window(cid, THRESHOLDS.get("velocity_window_minutes", 10))
    distinct_locs = _distinct_locations_in_window(cid, 60)
    travel_speed  = _geo_travel_speed(cid, dist)
    merch_risk    = MERCHANT_RISK.get(merch, 10)
    late_night    = THRESHOLDS.get("late_night_start",2) <= hour <= THRESHOLDS.get("late_night_end",5)

    triggered = []
    safe      = []
    rule_score = 0.0

    # ── 1. Velocity burst ──
    if window_vel >= 5:
        r = RULE_MAP.get("velocity_burst", {})
        dynamic_weight = min(r.get("base_weight",30) * (window_vel / 5), 45)
        conf  = r.get("confidence", 0.92)
        sev   = SEVERITY_MULT.get(r.get("severity","high"), 0.75)
        pts   = dynamic_weight * conf * sev
        rule_score += pts
        triggered.append({
            "id": "velocity_burst",
            "rule": f"Velocity burst: {window_vel} txns in 10 min",
            "impact": f"+{round(pts,1)}",
            "boost": round(pts/100, 4),
            "severity": r.get("severity","critical"),
            "confidence": round(conf*100,1),
            "category": "velocity",
            "dynamic_val": window_vel
        })
    elif window_vel >= 8:  # extreme
        r = RULE_MAP.get("extreme_velocity", {})
        conf  = r.get("confidence", 0.94)
        pts   = r.get("base_weight", 38) * conf
        rule_score += pts
        triggered.append({
            "id": "extreme_velocity",
            "rule": f"Extreme velocity: {window_vel} txns/hr",
            "impact": f"+{round(pts,1)}", "boost": round(pts/100,4),
            "severity":"critical","confidence":round(conf*100,1),
            "category":"velocity","dynamic_val":window_vel
        })

    # ── 2. Impossible geo-travel ──
    impossible_speed = THRESHOLDS.get("geo_impossible_speed_kmh", 800)
    if travel_speed > impossible_speed:
        r    = RULE_MAP.get("impossible_travel", {})
        conf = r.get("confidence", 0.97)
        sev  = SEVERITY_MULT.get(r.get("severity","critical"), 1.0)
        # Dynamic: faster = worse
        dynamic_weight = min(r.get("base_weight",40) * (travel_speed / impossible_speed), 55)
        pts  = dynamic_weight * conf * sev
        rule_score += pts
        triggered.append({
            "id": "impossible_travel",
            "rule": f"Impossible travel: {round(travel_speed)} km/h",
            "impact": f"+{round(pts,1)}","boost":round(pts/100,4),
            "severity":"critical","confidence":round(conf*100,1),
            "category":"geo","dynamic_val":round(travel_speed)
        })

    # ── 3. Multi-location velocity ──
    if distinct_locs >= 3:
        r    = RULE_MAP.get("velocity_location", {})
        conf = r.get("confidence", 0.90)
        pts  = r.get("base_weight",32) * conf * SEVERITY_MULT.get("critical",1.0)
        rule_score += pts
        triggered.append({
            "id":"velocity_location",
            "rule":f"Card used in {distinct_locs} distinct locations / 1hr",
            "impact":f"+{round(pts,1)}","boost":round(pts/100,4),
            "severity":"critical","confidence":round(conf*100,1),
            "category":"velocity","dynamic_val":distinct_locs
        })

    # ── 4. Dynamic amount deviation (per-user) ──
    dev_threshold = THRESHOLDS.get("amount_deviation_multiplier", 3.0)
    if dev > dev_threshold:
        r    = RULE_MAP.get("amount_deviation", {})
        conf = r.get("confidence", 0.85)
        sev  = SEVERITY_MULT.get(r.get("severity","high"),0.75)
        # Dynamic: scales with deviation ratio
        dynamic_weight = min(r.get("base_weight",25) * (dev / dev_threshold), 40)
        pts  = dynamic_weight * conf * sev
        rule_score += pts
        triggered.append({
            "id":"amount_deviation",
            "rule":f"Amount {round(dev,1)}× user average (${round(avg_sp)})",
            "impact":f"+{round(pts,1)}","boost":round(pts/100,4),
            "severity":"high","confidence":round(conf*100,1),
            "category":"behavioral","dynamic_val":round(dev,2)
        })

    # ── 5. Merchant risk profiling ──
    if merch_risk > 20:
        r    = RULE_MAP.get("unknown_merchant",{})
        conf = r.get("confidence",0.80)
        dynamic_weight = min(merch_risk * 0.8, 25)
        pts  = dynamic_weight * conf
        rule_score += pts
        triggered.append({
            "id":"unknown_merchant",
            "rule":f"High-risk merchant: {merch} (risk={merch_risk})",
            "impact":f"+{round(pts,1)}","boost":round(pts/100,4),
            "severity":"high","confidence":round(conf*100,1),
            "category":"merchant","dynamic_val":merch_risk
        })
    elif merch_risk > 12:
        pts = merch_risk * 0.3
        rule_score += pts
        triggered.append({
            "id":"merchant_elevated",
            "rule":f"Elevated-risk merchant: {merch}",
            "impact":f"+{round(pts,1)}","boost":round(pts/100,4),
            "severity":"medium","confidence":65.0,
            "category":"merchant","dynamic_val":merch_risk
        })

    # ── 6. International category ──
    if cat == "International":
        r   = RULE_MAP.get("international_txn",{})
        conf= r.get("confidence",0.65)
        pts = r.get("base_weight",14) * conf
        rule_score += pts
        triggered.append({
            "id":"international_txn",
            "rule":"International / cross-border transaction",
            "impact":f"+{round(pts,1)}","boost":round(pts/100,4),
            "severity":"medium","confidence":round(conf*100,1),
            "category":"merchant","dynamic_val":cat
        })

    # ── 7. Prior fraud — dynamic ──
    if prev >= 2:
        r    = RULE_MAP.get("prior_fraud",{})
        conf = r.get("confidence",0.95)
        dynamic_weight = min(r.get("base_weight",35) + (prev-2)*5, 50)
        pts  = dynamic_weight * conf
        rule_score += pts
        triggered.append({
            "id":"prior_fraud",
            "rule":f"{prev} prior fraud incidents on record",
            "impact":f"+{round(pts,1)}","boost":round(pts/100,4),
            "severity":"critical","confidence":round(conf*100,1),
            "category":"history","dynamic_val":prev
        })
    elif prev == 1:
        pts = 12.0
        rule_score += pts
        triggered.append({
            "id":"prior_fraud_single",
            "rule":"1 prior fraud incident on record",
            "impact":f"+{round(pts,1)}","boost":round(pts/100,4),
            "severity":"high","confidence":88.0,
            "category":"history","dynamic_val":prev
        })

    # ── 8. Late night (2–5 AM) ──
    if late_night:
        r    = RULE_MAP.get("late_night",{})
        conf = r.get("confidence",0.70)
        pts  = r.get("base_weight",15) * conf
        rule_score += pts
        triggered.append({
            "id":"late_night",
            "rule":f"Late-night transaction at {hour:02d}:00",
            "impact":f"+{round(pts,1)}","boost":round(pts/100,4),
            "severity":"medium","confidence":round(conf*100,1),
            "category":"temporal","dynamic_val":hour
        })

    # ── 9. High distance ──
    if dist > 200:
        r    = RULE_MAP.get("high_distance",{})
        conf = r.get("confidence",0.75)
        dynamic_weight = min(r.get("base_weight",18) * (dist/200), 30)
        pts  = dynamic_weight * conf
        rule_score += pts
        triggered.append({
            "id":"high_distance",
            "rule":f"Transaction {round(dist)} km from home",
            "impact":f"+{round(pts,1)}","boost":round(pts/100,4),
            "severity":"medium","confidence":round(conf*100,1),
            "category":"geo","dynamic_val":round(dist)
        })
    elif dist > 50:
        pts = 5.0
        rule_score += pts
        triggered.append({
            "id":"moderate_distance",
            "rule":f"Moderate distance from home ({round(dist)} km)",
            "impact":f"+{round(pts,1)}","boost":round(pts/100,4),
            "severity":"low","confidence":55.0,
            "category":"geo","dynamic_val":round(dist)
        })

    # ── 10. Absolute high amount ──
    if amount > 5000:
        r    = RULE_MAP.get("high_amount_absolute",{})
        conf = r.get("confidence",0.78)
        pts  = min(r.get("base_weight",20) * (amount/5000)**0.5, 30) * conf
        rule_score += pts
        triggered.append({
            "id":"high_amount_absolute",
            "rule":f"Very high amount: ${round(amount,0)}",
            "impact":f"+{round(pts,1)}","boost":round(pts/100,4),
            "severity":"high","confidence":round(conf*100,1),
            "category":"amount","dynamic_val":round(amount,2)
        })

    # ── SAFE signals ──
    if amount < 100 and vel <= 2 and prev == 0 and not late_night and dist < 30:
        safe.append({"rule":"Low-risk profile — small amount, known location","category":"behavioral","confidence":90.0})
    if merch in ("Amazon","Walmart","Netflix","Target"):
        safe.append({"rule":f"Trusted merchant: {merch}","category":"merchant","confidence":85.0})
    if 9 <= hour <= 20:
        safe.append({"rule":"Normal business hours","category":"temporal","confidence":70.0})
    if prev == 0:
        safe.append({"rule":"No prior fraud history","category":"history","confidence":80.0})

    # ── Confidence-weighted final score ──
    # Normalize to 0-1, cap at 0.60 for rule boost contribution
    rule_boost = min(rule_score / 100.0, 0.60)

    return triggered, safe, round(rule_score, 2), round(rule_boost, 4)


def get_rule_category_summary(triggered):
    """Group triggered rules by category for donut chart."""
    cats = {}
    for r in triggered:
        cat = r.get("category","other")
        if cat not in cats:
            cats[cat] = 0.0
        # Extract numeric impact
        try:
            cats[cat] += abs(float(r["impact"].replace("+","").replace("-","")))
        except:
            cats[cat] += 5.0
    return cats
