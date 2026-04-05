# FraudShield v5 🛡️ — Real-Time Credit Card Fraud Detection

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-2.3%2B-brightgreen.svg)](https://flask.palletsprojects.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-v1.7%2B-orange.svg)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Real-time](https://img.shields.io/badge/Real--time-WebSocket-blueviolet.svg)](https://flask-socketio.readthedocs.io/)

## 🚀 Elevator Pitch

**FraudShield v5** is a production-ready, **hybrid ML + Dynamic Rules** credit card fraud detection system. It processes transactions in real-time, delivering **explainable risk scores (0-100)** with SHAP breakdowns and actionable recommendations. Built for fraud analysts — login with `demo@fraudshield.ai` / `demo1234` and watch live fraud detection unfold.

**Solves**: False positives, black-box ML, delayed alerts. **For**: Banks, fintechs, payment processors.

## 📸 Visuals (App in Action)

### 🎯 Main Dashboard (Live Stats)
![Dashboard](https://via.placeholder.com/800x400/1e3a8a/ffffff?text=FraudShield+v5+Dashboard+%F0%9F%9A%A8+Live+Txns+%7C+Risk+Bands+%7C+Trends)
*Live transaction feed, fraud rate, hourly heatmap, recent alerts*

### 🔍 Transaction Analysis (SHAP + Rules)
![Analysis](https://via.placeholder.com/800x500/0f172a/22c55e?text=Deep+Analysis%3A+Risk+92%25+%F0%9F%A7%B9CRITICAL%0A%E2%8C%89+SHAP+Waterfall+%7C+Rule+Triggers+%7C+Recommendations)
*SHAP feature contributions, triggered rules (e.g., \"Velocity Burst: 7 txns/10min\"), risk breakdown*

**Pro Tip**: Run `python fraudshield_v5/app.py` → auto-opens browser → inject test txn via `/detect` → see live WebSocket updates!

## 📑 Table of Contents
- [Features](#features)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Complete Workflow](#complete-workflow)
- [Fraud Detection Rules](#fraud-detection-rules)
- [Architecture](#architecture)
- [Screenshots](#screenshots)
- [Model Training](#model-training)
- [API Reference](#api-reference)
- [Contributing](#contributing)
- [License](#license)

## ✨ Features
- **🔥 Hybrid Scoring**: XGBoost (65%) + Isolation Forest (20%) + Dynamic Rules (15%) → Risk Score 0-100
- **⚡ Real-time**: Live transaction stream via WebSocket → Dashboard auto-updates
- **🧠 Explainable AI**: SHAP TreeExplainer → Top reasons (e.g., \"amount +24% risk\"), waterfall plots
- **⚖️ 12 Dynamic Rules**: Velocity bursts, impossible geo-travel (>800km/h), 3x spend deviation, merchant risk
- **📊 Risk Bands**: LOW/MEDIUM/HIGH/CRITICAL + Confidence (calibrated) + Uncertainty
- **🚨 Alerts Queue**: Priority-sorted (Critical/High/Medium), workflow status
- **👥 Per-Customer Profiles**: Behavioral baselines (avg spend, txn velocity, risk history)
- **📈 Insights**: Model metrics (AUC 96-99%), feature importance, rule trigger heatmaps
- **🔧 Admin Panel**: Tune fraud threshold, retrain models, clear alerts, audit logs
- **💾 Export**: CSV history download
- **🔐 Multi-Role Auth**: Analyst/Admin/Viewer logins

## 🛠 Getting Started

### Prerequisites
- Python **3.9+**
- pip (latest)
- Git

### Installation (1 minute)
```bash
# Clone repo
git clone <this-repo-url>
cd fraudshield_v5_final

# Install dependencies
pip install -r fraudshield_v5/requirements.txt

# Models auto-train on first run (XGBoost + IsoForest)
```

### Run the App
```bash
cd fraudshield_v5
python app.py
```
✅ **Auto-opens** `http://127.0.0.1:5000/` in browser! Live stream starts immediately.

### Environment Variables (optional)
```bash
export SECRET_KEY='your-super-secret-key-here'
```
Default: `fraudshield-v5-key-secure`

### Demo Credentials
| Email                      | Password   | Role    |
|----------------------------|------------|---------|
| `demo@fraudshield.ai`      | `demo1234` | Analyst |
| `admin@fraudshield.ai`     | `admin1234`| Admin   |
| `analyst@fraudshield.ai`   | `analyst123`| Analyst |

## 💡 Usage

1. **Login** → **Dashboard**: Watch live txns, fraud rate, hourly trends
2. **Detect** (`/detect`): Fill form → Submit → Instant analysis (`/analysis/TXNxxxxxx`)
3. **Alerts** (`/alerts`): Review/block high-risk
4. **History** (`/history`): Paginated search/filter by risk band
5. **Insights** (`/insights`): Model perf (F1 91-95%), feature importance
6. **Admin** (`/admin`): Tune threshold, retrain → `Retraining queued`

**Quick Test**:
```
Amount: 4500 | Merchant: Unknown Vendor | Distance: 1200km | Prev Fraud: 2 → CRITICAL alert!
```

## 🔄 Complete Workflow

```
1. RAW INPUT → {amount, cust_id, merchant, hour, distance, velocity, ...}

2. UPDATE PROFILES → Per-cust: avg_spend, txn_history, risk_history, deviation_ratio

3. FEATURE ENGINEERING → 17 feats: amount_log, hour_sin/cos, distance_zscore, ...

4. ML PREDICT ────┐
   • XGBoost prob  │
   • IsoForest     │ → ml_norm (0-1), iso_norm (0-1), SHAP dict
   • SHAP explain  │

5. RULE ENGINE ───┤ → triggered_rules (e.g., \"velocity_burst:7\"), rule_boost (0-0.6)
   • 12 rules      │   safe_rules, category summary (velocity:32pts)

6. HYBRID SCORE ──┘ → combined = ml*0.65 + iso*0.20 + rules*0.15 → risk_score (0-100)

7. CATEGORIZE ───→ LOW(<35), MEDIUM(35-55), HIGH(55-70), CRITICAL(>70)
   + Confidence (Platt-calibrated) + Recommendations (\"🚨 BLOCK IMMEDIATELY\")

8. EMIT WEBSOCKET → UI live-updates → Alerts if risk ≥55
```

**Example Output** (risk 92, CRITICAL):
```
Top Reasons: amount(+24%), num_prev_fraud(+19%), distance(+15%)
Rules: velocity_burst(+30), impossible_travel(+40)
Recommendations: 🚨 Block Transaction Immediately | 🔒 Freeze Card
```

## 📋 Fraud Detection Rules

| ID                  | Name                        | Category   | Severity  | Description                          | Base Weight |
|---------------------|-----------------------------|------------|-----------|--------------------------------------|-------------|
| `velocity_burst`    | Transaction Velocity Burst | velocity  | **critical** | 5+ txns in last 10min              | +30        |
| `impossible_travel` | Impossible Geo Travel      | geo       | **critical** | Speed >800km/h between txns        | +40        |
| `amount_deviation`  | Spending Deviation         | behavioral| **high**    | Amount >3x user avg                 | +25 (dynamic)|
| `late_night`        | Late-Night Transaction     | temporal  | medium     | 02:00–05:00 high-risk hours         | +15        |
| `unknown_merchant`  | Unknown Merchant           | merchant  | **high**    | Risk score >20 (e.g., Unknown:28)   | +20        |
| `high_distance`     | Far from Home              | geo       | medium     | >200km from home                    | +18        |
| `prior_fraud`       | Prior Fraud History        | history   | **critical** | 2+ previous incidents               | +35        |
| `international_txn` | Cross-Border Txn           | merchant  | medium     | International merchant              | +14        |
| `velocity_location` | Multi-Location Velocity    | velocity  | **critical** | 3+ locations in 1hr                 | +32        |
| `high_amount_abs`   | Very High Amount           | amount    | **high**    | >$5000 absolute                     | +20        |
| `new_merchant_type` | New Merchant Category      | behavioral| low        | First time category                 | +8         |
| `extreme_velocity`  | Extreme Frequency          | velocity  | **critical** | 8+ txns/hour                        | +38        |

**Merchant Risk Profiles** (0-30): Amazon(5), Walmart(5), Unknown(28), ATM(18)...

## 🏗 Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌──────────────┐
│   Web UI        │◄───┤ WebSocket (live) │◄───│ In-Memory DB │
│ Dashboard/Alerts│    │   Flask-SocketIO │    │ Txns/Alerts  │
└──────────┬──────┘    └──────────────────┘    │ Profiles     │
           │                                   └──────┬─────┘
           │ Raw Txn ────────────────────────────────►│ Score Txn
           ▼                                            │
┌──────────┼────────┐                        ┌────────┼────────┐
│ /detect  │ /api   │                        │ ML     │ Rules  │
│ (manual) │ (prod) │◄──────────────────────►│Engine  │Engine  │
└──────────┘        │ Hybrid Score ──────────►│XGBoost │Dynamic │
                    │ (65/20/15%)             │SHAP    │12 Rules│
                    ▼                           └────────┘
┌──────────────────┐
│ Feature Store    │
│ 17+ engineered   │
└──────────────────┘
```

## 📸 Screenshots

1. **Landing + Login**: Clean hero, demo creds → Instant dashboard
2. **Dashboard**: Live feed (risk colors), fraud rate KPI, hourly heatmap, recent table
3. **Detection Form**: Dropdowns (merchants/devices), submit → Analysis page
4. **Analysis**: Risk score badge, SHAP waterfall (risk/safe bars), rule details, recs
5. **Alerts**: Priority table (Critical red), assign status
6. **Insights**: Confusion matrix, ROC-AUC 98%, feature bars (amount #1)
7. **Admin**: Threshold slider (0.55), retrain button, audit log

*(Replace placeholders with actual screenshots: capture via `python app.py` → browser → Snipping Tool)*

## 🎯 Model Training

Models auto-train on 1680 synthetic samples (1400 legit + 280 fraud):
```bash
python fraudshield_v5/app.py  # Trains if model/*.pkl missing
```
- **XGBoost**: 250 trees, depth 6, AUC ~98%
- **IsoForest**: Anomaly detection (contamination 14%)
- **Scaler**: StandardScaler on 17 features

Retraining: `/admin` → \"Retraining queued\" → New `model/*.pkl`

## 🔌 API Reference

| Endpoint          | Method | Payload/Example                  | Response                          |
|-------------------|--------|----------------------------------|-----------------------------------|
| `/api/predict`    | POST   | `{\"amount\":4500,\"merchant\":\"Unknown\"}` | `{\"risk_score\":92,\"rules\":[...],\"shap\":{}}` |
| `/api/stats`      | GET    | -                                | Live KPIs (total, fraud_rate=2.3%) |
| `/api/auth/login` | POST   | `{\"email\":\"demo@...\",\"pw\":\"demo1234\"}` | Session token                    |

## 🤝 Contributing

1. Fork → Clone → `pip install -r requirements.txt`
2. Add features (new rules in `config/rules.json`, retrain)
3. Test: Inject high-risk txn → Verify alerts/SHAP
4. PR with: Updated rules/metrics, screenshots

**Issues?** [Create Issue](https://github.com/yourusername/fraudshield_v5/issues)

## 📄 License

This project is [MIT licensed](LICENSE). See `LICENSE` for details.

---

**⭐ Loved it?** Star the repo! Built with ❤️ for fraud fighters. Questions? Open an issue.**

