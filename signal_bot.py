# -*- coding: utf-8 -*-
"""
AI Trading Signal Bot — MetaTrader5 + XGBoost

Author: Abdul Wasay Kandhir
Description:
    Generates BUY/SELL signals on BTC pairs using:
      • Higher-timeframe (HTF) trend guard
      • ML confidence gating (XGBoost + isotonic calibration)
      • Trigger rules (wicks, EMA slope) + persistent single-trade loop
      • ATR-based triple-barrier labeling for training/validation

Requirements:
    pip install MetaTrader5 pandas numpy scikit-learn xgboost

Notes:
    • Tested on Windows with MetaTrader 5 installed/logged in.
    • Credentials (if used) must be placed in a local config file (see below).
    • Educational use only. No financial advice.

Optional config (not committed):
    examples/sample_config.ini.example  ->  copy to ./config.ini and edit
"""

import configparser
import time
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import MetaTrader5 as mt5
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

# ========= CONFIG =========

SYMBOL_CANDIDATES: List[str] = ["BTCUSD", "BTCUSDm", "XBTUSD", "BTCUSD.a", "BTCUSD.i"]

TF_LTF: str = "M5"   # trading timeframe
TF_HTF: str = "H1"   # higher timeframe (trend guard)
HIST_BARS: int = 8000
POLL_SECS: int = 5
LOCAL_TZ: str = "Asia/Karachi"
MT5_PATH: Optional[str] = None  # set via config if needed

# Decision: always compute a side; ENTER only when gates pass
FORCE_DECISION: bool = True

# Labeling targets (tuned a bit for BTC vol; tweak as you like)
LBL_K_TP: float = 2.0      # TP = 2.0 * ATR (try 2.5/3.0 too)
LBL_K_SL: float = 1.0      # SL = 1.0 * ATR
LBL_HORIZ: int = 72        # look-ahead bars (~6h on M5)

# Entry gating
MIN_SIDE_CONF: float = 0.60   # require ≥60% for the chosen side
WICK_MIN: float = 0.18        # wick requirement for trigger bars (18%)
COOLDOWN_BARS: int = 6        # wait bars after SL before re-arming

REPORT_LAST_N: int = 120      # walk-forward sanity window

_TF = {
    "M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30, "H1": mt5.TIMEFRAME_H1, "H4": mt5.TIMEFRAME_H4
}


# ========= OPTIONAL CONFIG LOADER =========

def load_local_config(path: str = "config.ini") -> None:
    """
    Optionally override defaults from ./config.ini.
    File should contain sections like:
        [mt5]
        PATH = C:\\Program Files\\MetaTrader 5\\terminal64.exe
        [runtime]
        LOCAL_TZ = Asia/Karachi
    """
    global MT5_PATH, LOCAL_TZ
    cfg = configparser.ConfigParser()
    read_ok = cfg.read(path)
    if not read_ok:
        return
    if "mt5" in cfg and "PATH" in cfg["mt5"]:
        MT5_PATH = cfg["mt5"]["PATH"].strip() or None
    if "runtime" in cfg and "LOCAL_TZ" in cfg["runtime"]:
        LOCAL_TZ = cfg["runtime"]["LOCAL_TZ"].strip() or LOCAL_TZ


# ========= MT5 IO =========

def select_symbol() -> str:
    for sym in SYMBOL_CANDIDATES:
        info = mt5.symbol_info(sym)
        if info is not None:
            if not info.visible:
                mt5.symbol_select(sym, True)
            return sym
    raise RuntimeError(
        "No BTC symbol found. Add your broker's BTC symbol to SYMBOL_CANDIDATES."
    )


def mt5_init_and_symbol() -> str:
    ok = mt5.initialize(path=MT5_PATH) if MT5_PATH else mt5.initialize()
    if not ok:
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")
    sym = select_symbol()
    if not mt5.symbol_select(sym, True):
        raise RuntimeError(f"Symbol select failed: {sym}")
    return sym


def fetch(symbol: str, timeframe: str, bars: int) -> pd.DataFrame:
    rates = mt5.copy_rates_from_pos(symbol, _TF[timeframe], 0, bars)
    df = pd.DataFrame(rates)
    if df.empty:
        raise RuntimeError(f"No MT5 rates returned for {symbol} {timeframe}.")
    df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df.rename(columns={"tick_volume": "volume"}, inplace=True)
    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    return df[cols].sort_values("timestamp").reset_index(drop=True)


def fetch_latest(symbol: str, timeframe: str, n: int = 600) -> pd.DataFrame:
    return fetch(symbol, timeframe, n)


# ========= FEATURES =========

def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def add_common_features(out: pd.DataFrame) -> pd.DataFrame:
    out["ret1"] = out["close"].pct_change()

    # Wilder ATR(14)
    hl = out["high"] - out["low"]
    hc = (out["high"] - out["close"].shift()).abs()
    lc = (out["low"] - out["close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    rng = (out["high"] - out["low"]).replace(0, np.nan)
    out["ema20"] = ema(out["close"], 20)
    out["ema50"] = ema(out["close"], 50)
    out["ema200"] = ema(out["close"], 200)

    out["c_e20"] = out["close"] / out["ema20"] - 1
    out["e20_e50"] = out["ema20"] / out["ema50"] - 1
    out["e50_e200"] = out["ema50"] / out["ema200"] - 1

    # Wick metrics
    body_max = out[["open", "close"]].max(axis=1)
    body_min = out[["open", "close"]].min(axis=1)
    out["upper_wick_pct"] = ((out["high"] - body_max) / rng).clip(lower=0).fillna(0)
    out["lower_wick_pct"] = ((body_min - out["low"]) / rng).clip(lower=0).fillna(0)

    # Range/ATR scaling
    out["rng_pct"] = rng / out["close"].shift(1)
    out["atr_pct"] = out["atr"] / out["close"]

    # Momentum & regime
    out["ema20_slope"] = out["ema20"] - out["ema20"].shift(5)
    out["ema50_slope"] = out["ema50"] - out["ema50"].shift(5)
    out["trend_long"] = (out["ema20"] > out["ema200"]).astype(int)
    out["vol_regime"] = out["atr"] / out["atr"].rolling(50).mean()

    # RSI & z-scores
    def rsi(src: pd.Series, n: int) -> pd.Series:
        d = src.diff()
        up = np.maximum(d, 0.0)
        dn = np.maximum(-d, 0.0)
        rs = ema(up, n) / (ema(dn, n) + 1e-12)
        return 100 - (100 / (1 + rs))

    out["rsi7"] = rsi(out["close"], 7)
    out["rsi14"] = rsi(out["close"], 14)
    r5 = out["ret1"].rolling(5)
    r20 = out["ret1"].rolling(20)
    out["zret5"] = (out["ret1"] - r5.mean()) / (r5.std() + 1e-9)
    out["zret20"] = (out["ret1"] - r20.mean()) / (r20.std() + 1e-9)

    for n in [1, 2, 3]:
        out[f"c_e20_l{n}"] = out["c_e20"].shift(n)
        out[f"rsi7_l{n}"] = out["rsi7"].shift(n)
        out[f"zret5_l{n}"] = out["zret5"].shift(n)
    return out


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    return add_common_features(df.copy())


def make_features_htf(df: pd.DataFrame) -> pd.DataFrame:
    out = add_common_features(df.copy())
    out["htf_trend_up"] = (out["ema20"] > out["ema200"]).astype(int)
    return out


# ========= LABELS (big-swing) =========

def triple_barrier_labels(
    df: pd.DataFrame, k_tp: float = LBL_K_TP, k_sl: float = LBL_K_SL, T: int = LBL_HORIZ
) -> pd.Series:
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr = df["atr"].values
    n = len(df)
    y = np.full(n, np.nan)
    for i in range(n):
        if i + 1 >= n or np.isnan(atr[i]):
            continue
        entry = close[i]
        tp = entry + k_tp * atr[i]
        sl = entry - k_sl * atr[i]
        end = min(n - 1, i + T)
        hit = 0
        for j in range(i + 1, end + 1):
            if high[j] >= tp:
                hit = 1
                break  # TP first
            if low[j] <= sl:
                hit = -1
                break  # SL first
        if hit == 1:
            y[i] = 1
        elif hit == -1:
            y[i] = 0
    return pd.Series(y, index=df.index, name="y")


# ========= TRAIN =========

def train_model(df_feat: pd.DataFrame) -> Tuple[CalibratedClassifierCV, List[str]]:
    dfm = df_feat.dropna().copy()
    dfm["y"] = triple_barrier_labels(dfm)
    dfm = dfm.dropna(subset=["y"])
    y = dfm["y"].astype(int).values
    cols = dfm.drop(columns=["timestamp", "y"]).select_dtypes(include=[np.number]).columns.tolist()
    X = dfm[cols].values

    # CV AUC (sanity)
    tscv = TimeSeriesSplit(n_splits=5)
    aucs = []
    for tr, va in tscv.split(X):
        base = XGBClassifier(
            n_estimators=800, max_depth=6, learning_rate=0.045,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=2.5,
            tree_method="hist", random_state=42
        )
        clf = CalibratedClassifierCV(base, method="isotonic", cv=3)
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[va])[:, 1]
        aucs.append(roc_auc_score(y[va], p))
    print(f"[TRAIN] CV AUC: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")

    base = XGBClassifier(
        n_estimators=1100, max_depth=6, learning_rate=0.04,
        subsample=0.95, colsample_bytree=0.95, reg_lambda=2.5,
        tree_method="hist", random_state=42
    )
    final = CalibratedClassifierCV(base, method="isotonic", cv=3)
    final.fit(X, y)
    return final, cols


# ========= DECISION & TRIGGERS =========

def side_and_conf_from_p(p: float) -> Tuple[str, float]:
    if FORCE_DECISION:
        if p >= 0.50:  # BUY side
            return "BUY", p
        return "SELL", (1.0 - p)
    return ("BUY", p) if p >= 0.55 else ("SELL", 1.0 - p)


def htf_trend_is_ok(htf_feat: pd.DataFrame, side: str) -> bool:
    htf = htf_feat.dropna().iloc[-1]
    up = bool(htf.get("htf_trend_up", 0))
    return (side == "BUY" and up) or (side == "SELL" and not up)


def trigger_ok(side: str, row: pd.Series) -> bool:
    if side == "SELL":
        return (row["c_e20"] < 0) and (row["upper_wick_pct"] >= WICK_MIN) and (row["ema20_slope"] < 0)
    return (row["c_e20"] > 0) and (row["lower_wick_pct"] >= WICK_MIN) and (row["ema20_slope"] > 0)


def build_levels(entry: float, atr: float, side: str) -> Tuple[float, float]:
    if side == "BUY":
        tp = entry + LBL_K_TP * atr
        sl = entry - LBL_K_SL * atr
    else:
        tp = entry - LBL_K_TP * atr
        sl = entry + LBL_K_SL * atr
    return float(tp), float(sl)


# ========= QUICK REPORT =========

def backtest_last_n(symbol: str, n_last: int = REPORT_LAST_N):
    df_raw = fetch_latest(symbol, TF_LTF, 1200)
    df_feat = make_features(df_raw.copy()).dropna().reset_index(drop=True)
    cut = max(400, len(df_feat) - n_last)
    train_df = df_feat.iloc[:cut].copy()
    test_df = df_feat.iloc[cut:].copy()

    model, cols = train_model(train_df)
    X = test_df.drop(columns=["timestamp"]).select_dtypes(include=[np.number]).values
    P = model.predict_proba(X)[:, 1]
    test_df = test_df.assign(P=P)
    test_df["signal"] = np.where(test_df["P"] >= 0.50, "BUY", "SELL")
    test_df["side_conf"] = np.where(test_df["signal"] == "BUY", test_df["P"], 1.0 - test_df["P"])

    lab_full = triple_barrier_labels(df_feat)
    test_df["y"] = lab_full.iloc[test_df.index].values

    mask = test_df["y"].isin([0, 1]) & (test_df["side_conf"] >= MIN_SIDE_CONF)
    talked = test_df[mask]
    wins = ((talked["signal"] == "BUY") & (talked["y"] == 1)) | ((talked["signal"] == "SELL") & (talked["y"] == 0))
    winrate = wins.mean() * 100 if len(talked) > 0 else float("nan")
    avg_conf = talked["side_conf"].mean() * 100 if len(talked) > 0 else float("nan")

    print(f"\n[REPORT] Last {n_last} bars on {symbol} (min conf {int(MIN_SIDE_CONF*100)}%)")
    print(f"- Considered trades (met conf & resolved): {len(talked)} / {len(test_df)}")
    print(f"- Win rate: {winrate:.1f}%")
    print(f"- Avg side-confidence: {avg_conf:.1f}%")

    return model, cols


# ========= MAIN (Persistent Trade Engine with Gates) =========

def main():
    load_local_config()  # optional overrides from ./config.ini

    print("[BOOT] Initializing MT5...")
    symbol = mt5_init_and_symbol()
    print(f"[BOOT] Using symbol: {symbol}")

    print(f"[BOOT] Fetching {HIST_BARS} bars of {symbol} {TF_LTF} & {TF_HTF}...")
    hist_ltf = fetch(symbol, TF_LTF, HIST_BARS)
    hist_htf = fetch(symbol, TF_HTF, 1200)

    feat_ltf = make_features(hist_ltf)
    feat_htf = make_features_htf(hist_htf)

    print("[BOOT] Training...")
    model, cols = train_model(feat_ltf)
    print("[LIVE] Persistent mode — one trade at a time (HTF guard + trigger + confidence).")

    # quick sanity report
    backtest_last_n(symbol, n_last=REPORT_LAST_N)

    last_ts_ltf = hist_ltf["timestamp"].iloc[-1]
    last_ts_htf = hist_htf["timestamp"].iloc[-1]
    active = None
    cooldown_left = 0

    while True:
        try:
            live_ltf = fetch_latest(symbol, TF_LTF, 600)
            live_htf = fetch_latest(symbol, TF_HTF, 300)

            ts_ltf = live_ltf["timestamp"].iloc[-1]
            ts_htf = live_htf["timestamp"].iloc[-1]

            if ts_htf > last_ts_htf:
                last_ts_htf = ts_htf
                feat_htf = make_features_htf(live_htf)

            if ts_ltf > last_ts_ltf:
                last_ts_ltf = ts_ltf
                feat_ltf = make_features(live_ltf)
                row = feat_ltf.dropna().iloc[-1]
                ts_local = ts_ltf.tz_convert(LOCAL_TZ)

                if active is None:
                    if cooldown_left > 0:
                        cooldown_left -= 1
                    else:
                        x = row[cols].values.reshape(1, -1)
                        p = float(model.predict_proba(x)[0, 1])
                        side, side_conf = side_and_conf_from_p(p)
                        if (
                            side_conf >= MIN_SIDE_CONF
                            and htf_trend_is_ok(feat_htf, side)
                            and trigger_ok(side, row)
                        ):
                            entry = float(row["close"])
                            atr = float(row["atr"])
                            tp, sl = build_levels(entry, atr, side)
                            active = dict(side=side, entry=entry, tp=tp, sl=sl,
                                          conf=side_conf, ts_entry=ts_ltf)
                            print(f"[{ts_local:%Y-%m-%d %H:%M}] {symbol} {TF_LTF} → {side} | "
                                  f"Confidence={side_conf*100:.2f}%")
                            print(f"Entry={entry:.2f} | TP={tp:.2f} | SL={sl:.2f}")
                else:
                    high = float(row["high"])
                    low = float(row["low"])
                    closed = None
                    result = None

                    if active["side"] == "BUY":
                        if high >= active["tp"]:
                            closed, result = active["tp"], "TP ✅"
                        elif low <= active["sl"]:
                            closed, result = active["sl"], "SL ❌"
                    else:
                        if low <= active["tp"]:
                            closed, result = active["tp"], "TP ✅"
                        elif high >= active["sl"]:
                            closed, result = active["sl"], "SL ❌"

                    if closed is not None:
                        rr = (abs(active["tp"] - active["entry"])
                              / max(1e-9, abs(active["entry"] - active["sl"])))
                        hold_min = int((ts_ltf - active["ts_entry"]).total_seconds() // 60)
                        print(f"[{ts_local:%Y-%m-%d %H:%M}] {result} at {closed:.2f} | "
                              f"Held {hold_min} min | R:R≈{rr:.2f}")
                        if "SL" in result:
                            cooldown_left = COOLDOWN_BARS
                        active = None

            time.sleep(POLL_SECS)
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"[WARN] {e}")
            time.sleep(5)

    mt5.shutdown()
    print("[EXIT] MT5 shutdown.")


if __name__ == "__main__":
    main()
