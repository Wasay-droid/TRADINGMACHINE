# AI Trading Signal Bot — MetaTrader5 + XGBoost

Predictive trading signal generator for **BTCUSD** (and broker variants) using:
- Higher-timeframe (HTF) **trend guard**
- **XGBoost** classifier + **isotonic calibration** for reliable probabilities
- **Trigger rules** (wicks, EMA slope) and a **persistent single-trade loop**
- **ATR triple-barrier** labeling for supervised training

> **Educational use only. No financial advice.** This project is for learning ML + time-series engineering with MetaTrader 5 data.

---

## ✨ Features
- Multi-symbol discovery (tries common BTC symbols across brokers)
- Walk-forward CV via `TimeSeriesSplit` with AUC reporting
- Confidence gating + HTF regime filter to reduce choppy entries
- ATR-scaled TP/SL levels, cooldown after SL
- Simple live loop: one trade at a time, console logs with timestamps

---

## 📦 Requirements
- **Windows** with **MetaTrader 5** installed & logged in (demo is fine)
- **Python 3.9+**
- Libraries in `requirements.txt`

Install:
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac (if testing without MT5 live)
source .venv/bin/activate

pip install -r requirements.txt
